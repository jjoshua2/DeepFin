"""--value-head-lr-mult: the value head's optimizer step scaled by M, nothing else changed.

The mechanism (simple_rl/learn.py ValueHeadStepScale) is a step pre/post hook pair on the
trainer's optimizer that sets each WDL value-head parameter to old + M * (new - old). These
tests pin: M = 1 installs nothing and trains bit-identically to a trainer that never heard of
the flag; M = 0.25 moves the head exactly 0.25x and every other parameter and every optimizer
moment exactly as at M = 1 (nadamw, muon, aurora); a phase continued under
--optimizer-state continue from a checkpoint trained without the flag restores the moments
exactly; the head classification is exactly the parameters only the WDL output reaches, on
the scratch s256x8 net and the production config; run_config pinning and the legacy default.
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from chess_anti_engine.simple_rl.learn import (
    TrainSettings,
    ValueHeadStepScale,
    attach_value_head_lr,
    build_trainer,
    continue_optimizer,
    value_head_parameters,
)
from tests.simple_rl_helpers import tiny_model_config

_REPO = Path(__file__).resolve().parents[1]

# The scratch loop's net (operations bank rl-scratch-gumbel-20261206, models/s256x8.json), as overrides of
# ModelConfig(); its unique-storage parameter count is in the 2026-12-06 scratch-loop record.
S256X8: dict[str, Any] = {
    "arc_attention_bias": "none", "aux_policy_head_dim": 128, "categorical_head_coupled": True,
    "dynamic_relation_count": 5, "embed_dim": 256, "embed_dim_by_layer": None, "enable_policy_sf_head": True,
    "ffn_mult": 1.5, "ffn_mult_by_layer": None, "history_rep_fix": True, "input_extra_features": "v2_threats",
    "input_global_embedding": "none", "input_global_embedding_channels": 0,
    "input_history_encoding": "lc0_root_legacy_meta", "input_pos_encoding": "arc_adapter",
    "input_square_embedding": "none", "kind": "transformer", "num_heads": 8, "num_layers": 8,
    "phase_output_adapter": False, "phase_output_adapter_dim": 64, "phase_piece_thresholds": [13, 22],
    "phase_smolgen": False, "policy_dynamic_relations": False, "policy_embedding_mode": "linear",
    "policy_encoding": "lc0_1858", "qkv_projection": "split", "smolgen_bias_norm": "center_rms",
    "smolgen_bias_scale": "layer_head", "smolgen_gen_sz": 256, "smolgen_hidden_channels": 32,
    "smolgen_hidden_sz": 256, "smolgen_mode": "per_layer", "smolgen_pooling": "flatten",
    "smolgen_relation_basis": True, "smolgen_relation_coeff_norm": "none", "smolgen_relation_norm": "none",
    "smolgen_relation_scale": "none", "use_deepnorm": True, "use_dynamic_relations": False,
    "use_gradient_checkpointing": False, "use_nla": False, "use_qk_rmsnorm": False, "use_smolgen": True,
}
S256X8_PARAMS = 16_001_237


def _scheduled(steps: int, batch: int = 8) -> Any:
    from tests.test_simple_rl_learn import _scheduled as scheduled

    return scheduled(batch * steps, [np.arange(batch * i, batch * (i + 1)) for i in range(steps)])


def _trainer(settings: TrainSettings, seed: int = 0) -> Any:
    torch.manual_seed(seed)
    return build_trainer(tiny_model_config(), settings, log_dir=None)


def _params(trainer: Any) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in trainer.model.named_parameters()}


def _opt_tensors(trainer: Any) -> dict[str, torch.Tensor]:
    """Every optimizer state tensor, keyed by parameter name and state key."""
    names = {id(p): n for n, p in trainer.model.named_parameters()}
    out: dict[str, torch.Tensor] = {}
    for p, st in trainer.opt.state.items():
        for k, v in st.items():
            if torch.is_tensor(v):
                out[f"{names[id(p)]}:{k}"] = v.detach().clone()
    return out


def _head_names(trainer: Any) -> set[str]:
    return {n for n, _ in value_head_parameters(trainer.model)}


def test_multiplier_one_installs_nothing_and_trains_bit_identically() -> None:
    base = TrainSettings(device="cpu", mirror_prob=0.0, lr=1e-3)
    today = _trainer(base)
    flagged = _trainer(dataclasses.replace(base, value_head_lr_mult=1.0))
    assert attach_value_head_lr(flagged, dataclasses.replace(base, value_head_lr_mult=1.0)) is None
    for t in (today, flagged):
        t.train_steps(_scheduled(3), batch_size=8, steps=3)
    a, b = _params(today), _params(flagged)
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)
    oa, ob = _opt_tensors(today), _opt_tensors(flagged)
    assert oa
    assert oa.keys() == ob.keys()
    assert all(torch.equal(oa[k], ob[k]) for k in oa)


@pytest.mark.parametrize("optimizer", ["nadamw", "muon", "aurora"])
def test_quarter_multiplier_scales_only_the_value_head_step(optimizer: str) -> None:
    """One step from the same state and batch: the head moves exactly 0.25x (to float rounding of
    old + 0.25 * delta), every other parameter and every optimizer moment bit-identically."""
    base = TrainSettings(device="cpu", mirror_prob=0.0, lr=1e-3, optimizer=optimizer)
    quarter = dataclasses.replace(base, value_head_lr_mult=0.25)
    ref, scaled = _trainer(base), _trainer(quarter)
    p0 = _params(ref)
    assert all(torch.equal(p0[k], v) for k, v in _params(scaled).items())
    hook = attach_value_head_lr(scaled, quarter)
    assert isinstance(hook, ValueHeadStepScale)
    for t in (ref, scaled):
        t.train_steps(_scheduled(1), batch_size=8, steps=1)
    pr, ps = _params(ref), _params(scaled)
    head = _head_names(ref)
    assert head == {f"value_wdl.{s}" for s in ("token_proj.weight", "token_proj.bias", "net.0.weight", "net.0.bias",
                                                 "net.2.weight", "net.2.bias")}
    moved = 0
    for n in p0:
        if n in head:
            d_ref, d_scaled = pr[n] - p0[n], ps[n] - p0[n]
            tol = 4 * torch.finfo(torch.float32).eps * float(p0[n].abs().max().clamp_min(1e-30))
            assert torch.allclose(d_scaled, 0.25 * d_ref, rtol=1e-5, atol=tol), n
            moved += int(d_ref.abs().max() > 0)
        else:
            assert torch.equal(pr[n], ps[n]), n
    assert moved == len(head)  # every head tensor actually stepped (a 0-delta head would pass vacuously)
    oa, ob = _opt_tensors(ref), _opt_tensors(scaled)
    assert oa.keys() == ob.keys()
    assert all(torch.equal(oa[k], ob[k]) for k in oa)
    st = hook.state()
    assert st["steps"] == 1
    assert math.sqrt(st["applied_sq"] / st["computed_sq"]) == pytest.approx(0.25, rel=1e-4)


def _phase_checkpoint(tmp_path: Path) -> Path:
    """A trainer checkpoint written after two steps trained WITHOUT the flag (the previous phase)."""
    t = _trainer(TrainSettings(device="cpu", mirror_prob=0.0, lr=1e-3))
    t.train_steps(_scheduled(2), batch_size=8, steps=2)
    path = tmp_path / "prev.pt"
    t.save(path)
    return path


def test_continue_from_a_checkpoint_trained_without_the_flag_keeps_the_moments(tmp_path: Path) -> None:
    ckpt = _phase_checkpoint(tmp_path)
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)["opt"]
    base = TrainSettings(device="cpu", mirror_prob=0.0, lr=1e-3, optimizer_state="continue")
    quarter = dataclasses.replace(base, value_head_lr_mult=0.25)
    ref, scaled = _trainer(base, seed=5), _trainer(quarter, seed=6)  # different fresh inits: the restore decides
    continue_optimizer(ref, ckpt, base)
    continue_optimizer(scaled, ckpt, quarter)
    hook = attach_value_head_lr(scaled, quarter)
    assert hook is not None
    # The restored moments ARE the checkpoint's, index for index (the layout is untouched by the flag).
    state = scaled.opt.state_dict()["state"]
    assert state.keys() == saved["state"].keys()
    for i, st in saved["state"].items():
        for k, v in st.items():
            if torch.is_tensor(v):
                assert torch.equal(state[i][k], v), (i, k)
    p0 = _params(scaled)
    assert all(torch.equal(p0[k], v) for k, v in _params(ref).items())
    step0 = int(scaled.step)
    for t in (ref, scaled):
        t.train_steps(_scheduled(1), batch_size=8, steps=1)
    assert int(scaled.step) == step0 + 1  # the step count continued too
    pr, ps = _params(ref), _params(scaled)
    head = _head_names(ref)
    for n in p0:
        if n in head:
            tol = 4 * torch.finfo(torch.float32).eps * float(p0[n].abs().max().clamp_min(1e-30))
            assert torch.allclose(ps[n] - p0[n], 0.25 * (pr[n] - p0[n]), rtol=1e-5, atol=tol), n
        else:
            assert torch.equal(pr[n], ps[n]), n
    oa, ob = _opt_tensors(ref), _opt_tensors(scaled)
    assert all(torch.equal(oa[k], ob[k]) for k in oa)


def test_train_generation_continues_a_flagless_phase_and_records_the_realised_ratio(tmp_path: Path) -> None:
    from chess_anti_engine.simple_rl.learn import train_generation
    from tests.simple_rl_helpers import save_tiny_checkpoint
    from tests.test_simple_rl_learn import _write_generation

    run = tmp_path / "run"
    (run / "gen_0000").mkdir(parents=True)
    save_tiny_checkpoint(run / "gen_0000" / "model.pt")
    for g in (1, 2):
        _write_generation(run, g, 40)
    common: dict[str, Any] = {"device": "cpu", "batch_size": 8, "holdout_frac": 0.0, "seed": 1, "lr": 1e-3,
              "optimizer_state": "continue"}
    g0 = run / "gen_0000" / "model.pt"
    s1 = train_generation(run_dir=run, generation=1, init_checkpoint=g0, prev_trainer_checkpoint=None,
                          settings=TrainSettings(**common))
    off = s1["value_head_lr"]
    assert (off["mult"], off["applied"], off["head_params"]) == (1.0, False, 6)
    assert "steps_scaled" not in off
    assert off["final_effective_lr"] == pytest.approx([1e-3] * len(off["param_groups"]))
    assert off["peak_effective_lr"] == pytest.approx([1e-3] * len(off["param_groups"]))
    prev = run / "gen_0001" / "train" / "model.pt"
    s2 = train_generation(run_dir=run, generation=2, init_checkpoint=prev, prev_trainer_checkpoint=prev,
                          settings=TrainSettings(**common, value_head_lr_mult=0.25))
    rec = s2["value_head_lr"]
    assert s2["optimizer_continued"] is True
    assert rec["mult"] == 0.25
    assert rec["applied"] is True
    assert rec["steps_scaled"] == s2["updates"] > 0
    assert rec["realised_step_ratio"] == pytest.approx(0.25, rel=1e-3)
    assert rec["final_effective_lr"] == pytest.approx([0.25e-3] * len(rec["param_groups"]))
    assert rec["peak_effective_lr"] == pytest.approx([0.25e-3] * len(rec["param_groups"]))
    # The tensors the hooks scaled, read off the hook object, are the classification.
    assert rec["scaled_tensors"] == [f"value_wdl.{s}" for s in ("token_proj.weight", "token_proj.bias", "net.0.weight",
                                                               "net.0.bias", "net.2.weight", "net.2.bias")]
    assert rec["scaled_numel"] == rec["head_numel"]
    manifest = json.loads((run / "gen_0002" / "train" / "manifest.json").read_text())
    assert manifest["config"]["realised"]["value_head_lr"]["realised_step_ratio"] == rec["realised_step_ratio"]
    assert manifest["config"]["settings"]["value_head_lr_mult"] == 0.25


def _reachable(model: torch.nn.Module, out_key: str, outputs: dict[str, torch.Tensor]) -> set[int]:
    params = list(model.parameters())  # unique storage
    # allow_unused: an unreached parameter's grad is None (torch's stub types it as a Tensor).
    grads = cast("tuple[torch.Tensor | None, ...]", torch.autograd.grad(
        outputs[out_key].float().sum(), params, retain_graph=True, allow_unused=True))
    return {id(p) for p, g in zip(params, grads, strict=True) if g is not None}


# The loss weights the simple loop trains with (trainer_kwargs): which forward outputs they read. The sibling term and
# the KL-WDL anchor read `wdl`; the KL-policy anchor reads `policy_own`.
_TRAINED_OUTPUT_OF_WEIGHT = {"w_policy": "policy_own", "w_wdl": "wdl"}


def _trained_outputs() -> set[str]:
    """The outputs the simple loop gives a non-zero loss weight, read off trainer_kwargs (all flags at their defaults
    and at the most value-heavy settings): pins that nothing else is trained."""
    from chess_anti_engine.simple_rl.learn import trainer_kwargs

    out: set[str] = set()
    for settings in (TrainSettings(device="cpu"),
                     TrainSettings(device="cpu", w_wdl=2.0, value_search_weight=1.0, kl_wdl=0.1, kl_policy=0.1,
                                   kl_reference="ref.pt")):
        weights = {k for k, v in trainer_kwargs(settings).items()
                   if k.startswith("w_") and isinstance(v, (int, float)) and float(v) > 0}
        assert weights <= set(_TRAINED_OUTPUT_OF_WEIGHT), weights
        out |= {_TRAINED_OUTPUT_OF_WEIGHT[w] for w in weights}
    return out


def _check_classification(model: Any) -> dict[str, set[str]]:
    """Autograd on a real forward, from EVERY output: the scaled set is exactly value_wdl's / TinyNet.wdl's parameters,
    it is reached by `wdl`, and no other output the simple loop trains with a non-zero weight reaches any of it.
    Returns, per output, the head tensors it reaches (unique storage via ``parameters()``)."""
    model.train()
    planes = int(model.cfg.in_planes) if hasattr(model, "cfg") else int(model.trunk[0].in_channels)
    outputs = model(torch.randn(2, planes, 8, 8))
    head = dict(value_head_parameters(model))
    head_ids = {id(p): n for n, p in head.items()}
    own = getattr(model, "value_wdl", None) or model.wdl
    assert set(head_ids) == {id(p) for p in own.parameters()}
    reach = {k: {head_ids[i] for i in _reachable(model, k, outputs) if i in head_ids}
             for k, v in outputs.items() if torch.is_tensor(v) and v.requires_grad}
    assert reach["wdl"] == set(head)
    trained = _trained_outputs()
    assert trained == {"policy_own", "wdl"}
    for k in trained - {"wdl"}:
        key = k if k in reach else "policy"  # TinyNet names its policy output "policy"
        assert reach[key] == set(), (k, reach[key])
    return reach


def _numel(model: Any) -> int:
    return sum(p.numel() for _, p in value_head_parameters(model))


def test_classification_on_the_scratch_net_and_the_coupled_categorical_reach() -> None:
    from chess_anti_engine.model import ARCH_SCHEMA_VERSION, ModelConfig, build_model
    from chess_anti_engine.uci.model_loader import model_config_from_arch

    cfg = model_config_from_arch({"_schema_version": ARCH_SCHEMA_VERSION, **dataclasses.asdict(ModelConfig()),
                                  **S256X8})
    torch.manual_seed(0)
    model = build_model(cfg)
    assert sum(p.numel() for p in model.parameters()) == S256X8_PARAMS  # unique storage: the record's count
    reach = _check_classification(model)
    # token_proj 256x128+128, net.0 8192x128+128, net.2 128x3+3.
    assert _numel(model) == 256 * 128 + 128 + 8192 * 128 + 128 + 128 * 3 + 3
    # s256x8 couples the categorical head to value_wdl's hidden layer: that (weight-0) output reaches the stem.
    assert reach["categorical"] == {"value_wdl.token_proj.weight", "value_wdl.token_proj.bias",
                                    "value_wdl.net.0.weight", "value_wdl.net.0.bias"}
    assert all(not r for k, r in reach.items() if k not in ("wdl", "categorical"))


def test_classification_on_the_production_config() -> None:
    from chess_anti_engine.model import build_model, model_config_from_flat_config
    from chess_anti_engine.utils import flatten_run_config_defaults, load_yaml_file

    flat = flatten_run_config_defaults(load_yaml_file(str(_REPO / "configs" / "pbt2_small.yaml")))
    torch.manual_seed(0)
    model: Any = build_model(model_config_from_flat_config(flat))
    reach = _check_classification(model)
    d = int(model.value_wdl.token_proj.in_features)  # the trunk's output width
    assert _numel(model) == d * 128 + 128 + 8192 * 128 + 128 + 128 * 3 + 3
    assert all(not r for k, r in reach.items() if k != "wdl")


def test_classification_on_the_tiny_test_config() -> None:
    torch.manual_seed(0)
    reach = _check_classification(_trainer(TrainSettings(device="cpu")).model)
    assert all(not r for k, r in reach.items() if k != "wdl")


def test_a_coupled_categorical_head_trained_with_weight_is_refused() -> None:
    from chess_anti_engine.model import ARCH_SCHEMA_VERSION, ModelConfig
    from chess_anti_engine.uci.model_loader import model_config_from_arch
    from tests.simple_rl_helpers import TINY_ARCH

    cfg = model_config_from_arch({"_schema_version": ARCH_SCHEMA_VERSION, **dataclasses.asdict(ModelConfig()),
                                  **TINY_ARCH, "categorical_head_coupled": True})
    settings = TrainSettings(device="cpu", value_head_lr_mult=0.25)
    trainer = build_trainer(cfg, settings, log_dir=None)
    assert float(trainer._loss_kwargs["w_categorical"]) == 0.0  # the simple loop's setting: allowed
    allowed = attach_value_head_lr(trainer, settings)
    assert allowed is not None
    allowed.remove()
    trainer.w_categorical = 0.5  # what a config training the coupled head would set
    with pytest.raises(ValueError, match="coupled categorical head"):
        attach_value_head_lr(trainer, settings)


@pytest.mark.parametrize("optimizer", ["muon", "aurora"])
def test_the_orthogonalised_branch_is_linear_in_lr(optimizer: str) -> None:
    """No current matrix scope routes the value head into the Muon / Aurora matrix group (every scope selects
    ``blocks.`` tensors, and block_all_smolgen the smolgen generators), so the trainer-level tests exercise their AdamW branch. This checks the other branch on a
    synthetic matrix: the hook at lr equals a plain optimizer at M x lr, decoupled decay included, over 20 steps of a
    fixed gradient sequence, and the momentum buffers are identical."""
    from chess_anti_engine.train.aurora import AuroraWithAuxAdam
    from chess_anti_engine.train.muon import MuonWithAuxAdam

    torch.manual_seed(0)
    w0 = torch.randn(16, 24, dtype=torch.float64)
    grads = [torch.randn(16, 24, dtype=torch.float64) for _ in range(20)]
    lr, m, wd = 0.02, 0.25, 0.05

    def build(rate: float) -> tuple[torch.nn.Parameter, torch.optim.Optimizer]:
        p = torch.nn.Parameter(w0.clone())
        flag = "use_muon" if optimizer == "muon" else "use_aurora"
        group = {"params": [p], "lr": rate, "weight_decay": wd, flag: True}
        opt = (MuonWithAuxAdam([group]) if optimizer == "muon"
               else AuroraWithAuxAdam([group], aurora_polar_dtype=torch.float64, aurora_cuda_graphs=False))
        return p, opt

    p_hook, opt_hook = build(lr)
    p_ref, opt_ref = build(m * lr)
    ValueHeadStepScale(opt_hook, [("w", p_hook)], m)
    for g in grads:
        for p, o in ((p_hook, opt_hook), (p_ref, opt_ref)):
            p.grad = g.clone()
            o.step()
    moved = float((p_ref.detach() - w0).abs().max())
    assert moved > 1e-3
    assert float((p_hook.detach() - p_ref.detach()).abs().max()) <= 1e-12 * max(1.0, moved)
    for k, v in opt_ref.state[p_ref].items():
        if torch.is_tensor(v):
            assert torch.allclose(opt_hook.state[p_hook][k], v, rtol=0, atol=1e-12), k


def test_tinynet_head_and_unknown_models() -> None:
    from chess_anti_engine.model.tiny import TinyNet

    net = TinyNet(in_planes=8)
    assert [n for n, _ in value_head_parameters(net)] == ["wdl.0.weight", "wdl.0.bias", "wdl.2.weight", "wdl.2.bias"]
    with pytest.raises(ValueError, match="no known WDL value head"):
        value_head_parameters(torch.nn.Linear(2, 2))


def test_a_head_tensor_tied_outside_the_head_is_refused() -> None:
    from chess_anti_engine.model.tiny import TinyNet

    net = TinyNet(in_planes=8)
    net.trunk_alias = net.wdl[2]  # the same Linear bound under a second, non-head name
    with pytest.raises(ValueError, match="also bound outside the head"):
        value_head_parameters(net)


@pytest.mark.parametrize(("kwargs", "match"), [
    ({"value_head_lr_mult": 0.0}, r"\(0, 1\]"),
    ({"value_head_lr_mult": 1.5}, r"\(0, 1\]"),
    ({"value_head_lr_mult": -0.25}, r"\(0, 1\]"),
    ({"value_head_lr_mult": float("nan")}, r"\(0, 1\]"),
    ({"value_head_lr_mult": True}, r"\(0, 1\]"),
    ({"value_head_lr_mult": 0.25, "w_wdl": 0.0}, "nothing trains the value head"),
])
def test_out_of_range_or_ignored_multipliers_are_refused(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        TrainSettings(device="cpu", **kwargs).validate()


def test_cli_flag_reaches_the_settings_and_is_pinned_with_a_legacy_default(tmp_path: Path) -> None:
    from scripts import simple_rl_loop

    assert simple_rl_loop.ADDED_SINCE_PINNING["value_head_lr_mult"] == 1.0
    run = tmp_path / "r"
    run.mkdir()
    common = ["run", "--run-dir", str(run), "--openings-dir", str(tmp_path / "o"), "--generations", "1"]
    p = simple_rl_loop.parser()
    off = p.parse_args(common)
    assert simple_rl_loop.train_settings(off, run).value_head_lr_mult == 1.0
    on = p.parse_args([*common, "--value-head-lr-mult", "0.25"])
    assert simple_rl_loop.train_settings(on, run).value_head_lr_mult == 0.25
    simple_rl_loop.check_run_config(off, run)
    path = run / simple_rl_loop.RUN_CONFIG
    stored = json.loads(path.read_text())
    assert stored["settings"]["value_head_lr_mult"] == 1.0
    del stored["settings"]["value_head_lr_mult"]  # a run pinned by code that predates the flag
    path.write_text(json.dumps(stored))
    simple_rl_loop.check_run_config(off, run)  # resolves to 1.0: not a change
    assert json.loads(path.read_text())["changes"] == []
    with pytest.raises(SystemExit, match="value_head_lr_mult"):
        simple_rl_loop.check_run_config(on, run)
    allowed = p.parse_args([*common, "--value-head-lr-mult", "0.25", "--allow-config-change"])
    simple_rl_loop.check_run_config(allowed, run)
    after = json.loads(path.read_text())
    assert after["settings"]["value_head_lr_mult"] == 0.25
    assert after["changes"][-1]["diff"]["value_head_lr_mult"] == {"was": 1.0, "now": 0.25}


def test_resume_key_is_unchanged_at_the_default_and_keyed_otherwise(tmp_path: Path) -> None:
    from chess_anti_engine.simple_rl import learn

    (tmp_path / "init.pt").write_bytes(b"x")
    (tmp_path / "probe.npz").write_bytes(b"p")
    (tmp_path / "gen_0001" / "collect").mkdir(parents=True)
    (tmp_path / "gen_0001" / "collect" / "manifest.json").write_text("{}")

    def key(settings: TrainSettings) -> str:
        return learn.snapshot_resume_key(settings=settings, generation=1, init_checkpoint=tmp_path / "init.pt",
                                         prev_trainer_checkpoint=None, run_dir=tmp_path, gens=[1],
                                         probe_path=tmp_path / "probe.npz",
                                         batches=[(np.arange(4), np.zeros(0, np.int64))])

    base = TrainSettings(device="cpu")
    real_asdict = learn.asdict

    def old_asdict(obj: Any) -> dict[str, Any]:  # the settings as code without the field hashed them
        d = real_asdict(obj)
        del d["value_head_lr_mult"]
        return d

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(learn, "asdict", old_asdict)
        before = key(base)
    assert key(base) == before
    assert key(dataclasses.replace(base, value_head_lr_mult=0.25)) != before


def test_driver_flag_takes_effect_and_a_killed_phase_resumes_to_the_straight_one(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End to end through scripts/simple_rl_loop.py: the flag reaches the phase (realised ratio in metrics.json and
    in the snapshot's metrics), and a phase killed after a snapshot resumes -- hooks and their counters restored --
    to the uninterrupted phase's weights and record."""
    from chess_anti_engine.simple_rl import learn as learn_mod
    from scripts import simple_rl_loop
    from tests.test_simple_rl_resume import Killed, _setup
    from tests.test_simple_rl_snapshots_arms import _argv, _same, _train, _weights

    openings, model_config = _setup(tmp_path, monkeypatch)
    flag = ("--value-head-lr-mult", "0.25")
    straight = tmp_path / "straight"
    assert simple_rl_loop.main(_argv(straight, openings, model_config, *flag)) == 0
    summary = json.loads((_train(straight) / "metrics.json").read_text())["summary"]
    rec = summary["value_head_lr"]
    assert rec["applied"] is True
    assert rec["steps_scaled"] == summary["updates"] >= 2
    assert rec["realised_step_ratio"] == pytest.approx(0.25, rel=1e-3)
    k1 = summary["updates"] // 2
    argv = _argv(tmp_path / "killed", openings, model_config, *flag, "--snapshot-updates", str(k1))
    real = learn_mod.write_snapshot

    def die(**kw: Any) -> Any:
        real(**kw)
        raise Killed

    monkeypatch.setattr(learn_mod, "write_snapshot", die)
    with pytest.raises(Killed):
        simple_rl_loop.main(argv)
    monkeypatch.setattr(learn_mod, "write_snapshot", real)
    train = _train(tmp_path / "killed")
    snap = json.loads((train / "snapshots" / f"step_{k1}" / "metrics.json").read_text())["value_head_lr"]
    assert snap["steps_scaled"] == k1
    assert snap["realised_step_ratio"] == pytest.approx(0.25, rel=1e-3)
    assert simple_rl_loop.main(argv) == 0
    resumed = json.loads((train / "metrics.json").read_text())["summary"]
    assert resumed["resumed_from_snapshot"] == k1
    assert _same(_weights(train / "model.pt"), _weights(_train(straight) / "model.pt"))
    assert resumed["value_head_lr"]["steps_scaled"] == rec["steps_scaled"]
    assert resumed["value_head_lr"]["realised_step_ratio"] == pytest.approx(rec["realised_step_ratio"], rel=1e-9)
