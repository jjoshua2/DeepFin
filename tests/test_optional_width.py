"""Synthetic CPU checks for frozen two-head width schedules. No saved study data."""

import math
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from chess_anti_engine.model import ModelConfig, build_model
from scripts.optional_width import Routed, capacity, make


def _new(offset=0.0, threshold=0.0):
    base = nn.Sequential(nn.Linear(16, 24), nn.Mish(), nn.Linear(24, 16))
    extra = nn.Sequential(nn.Linear(16, 384), nn.Mish(), nn.Linear(384, 16))
    fit = {"beta": [1.0] + [0.0] * 15, "offset": offset}
    return Routed(base, extra, fit, {"threshold": threshold}, 512).eval()


def _refused(key, f, *args):
    try:
        f(*args)
    except ValueError as exc:
        if key not in str(exc):
            raise
        return
    raise AssertionError(f"missed {key}")


class _Operations(TorchDispatchMode):
    """Check for host tensor reads, ranking or variable-length operations in the captured region."""

    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func).split(".")[1]
        assert name not in {"_local_scalar_dense", "nonzero", "masked_select", "topk", "sort", "argsort"}
        self.names.append(name)
        return func(*args, **(kwargs or {}))


@torch.no_grad()
def test_actual_mask_even_when_selected_count_and_output_are_unchanged():
    class Rotate(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func is torch.ops.aten.gt.Scalar and result.shape == (64,):
                return result.roll(1)
            return result

    route = _new()
    for p in route.extra.parameters():
        p.zero_()
    h = torch.full((64, 64, 16), -1.0)
    h[::4, :, 0] = 1.0
    ref = route(h)
    _, correct = route.audit(64)
    assert route.counts() == (16, 32, 64)
    with Rotate():
        got = route(h)
    assert torch.equal(got, ref)
    assert route.counts() == (32, 64, 128)
    assert torch.equal(route._mask[:64], correct.roll(1))
    _refused("device mask", route.audit, 64)


@torch.no_grad()
def test_static_schedule():
    route = _new()
    widths = {1: 1, 12: 12, 32: 32, 63: 63, 64: 32, 65: 33, 100: 50, 128: 64, 168: 84, 384: 192, 512: 256}
    assert {n: capacity(n) for n in widths} == widths
    assert route.counts() == (0, 0, 0)
    bindings = [b.data_ptr() for b in route.buffers()]
    calls = []
    hooks = [layer.register_forward_hook(lambda _, a, y, i=i: calls.append((i, len(y)))) for i, layer in enumerate(
        route.extra)]
    for n, c in widths.items():
        h = torch.randn(n, 64, 16)
        h[:, :, 0] = -1
        mask = torch.zeros(n, dtype=torch.bool)
        mask[torch.randperm(n)[:c]] = True
        h[mask, :, 0] = 1
        before = route.counts()
        calls.clear()
        got = route(h)
        assert calls == [(i, c) for i in range(3)]
        assert route.counts() == (before[0] + c, before[1] + c, before[2] + n)
        scores, selected = route.audit(n)
        assert torch.equal(mask, selected)
        assert torch.equal(scores, h[:, 0, 0].double())
        short = route.base(h)
        reference = torch.where(mask[:, None, None], short + route.extra(h), short)
        torch.testing.assert_close(got, reference, atol=2e-6, rtol=1e-5)
        assert torch.equal(got[~mask], short[~mask])
    for hook in hooks:
        hook.remove()
    assert bindings == [b.data_ptr() for b in route.buffers()]


@torch.no_grad()
def test_partition_and_padding():
    route = _new()
    h = torch.randn(65, 64, 16)
    h[:, :, 0] = -1
    operations = []
    chosen = 0
    for picks in ([], [0], [64], [2, 9, 13, 27, 64], list(range(1, 65, 2))):
        sample = h.clone()
        sample[picks, :, 0] = 1
        with _Operations() as trace:
            y = route(sample)
        operations.append(trace.names)
        chosen += len(picks)
        score, mask = route.audit(65)
        assert mask.nonzero().flatten().tolist() == picks
        ref = route.base(sample)
        if picks:
            ref[picks] += route.extra(sample[picks])
        torch.testing.assert_close(y, ref, atol=2e-6, rtol=1e-5)
        assert torch.equal(score, sample[:, 0, 0].double())
    assert all(names == operations[0] for names in operations)
    assert route.counts() == (chosen, 5 * 33, 5 * 65)
    h[0, :, 0] = 1
    h[-1] = h[0]
    y = route(h)
    _, mask = route.audit(65)
    single = route(h[-1:])
    torch.testing.assert_close(single[0], y[-1], atol=2e-6, rtol=1e-5)
    assert route.audit(1)[1].item()
    assert mask[[0, -1]].all()
    before = route.counts()
    route.set_live(3)
    h[3:, :, 0] = 1
    h[4, :, 0] = 0
    y = route(h)
    scores, selected = route.audit(65)
    assert scores[3:].isneginf().all()
    assert selected.sum() == 1
    assert torch.equal(y[3:], route.base(h)[3:])
    route.set_live(0)
    assert torch.equal(route(h), route.base(h))
    assert not route.audit(65)[1].any()
    assert route.counts() == (before[0] + 1, before[1] + 66, before[2] + 3)
    route.set_live()
    _refused("prefix", route.set_live, -1)


@torch.no_grad()
def test_faults_and_fp64_boundaries():
    h = -torch.ones(65, 64, 16)
    for count in (34, 65):
        x = h.clone()
        x[:count, :, 0] = 1
        route = _new()
        route(x)
        assert route.counts() == (count, 33, 65)
        _refused("overflow=True", route.audit, 65)
        route(h)
        _refused("overflow=True", route.check)
    for value, expected in [(0, "tie=True"), (math.nan, "bad_score_or_prefix=True")]:
        route = _new()
        x = h.clone()
        x[-1, :, 0] = value
        route(x)
        route(h)
        _refused(expected, route.check)
    route = _new()
    route.set_live(66)
    route(h)
    _refused("prefix=True", route.check)
    for up in (True, False):
        route = _new(math.nextafter(1., 2. if up else 0.), 1.)
        route(torch.zeros_like(h[:1]))
        assert bool(route.audit(1)[1].item()) == up


@torch.no_grad()
def test_frozen_width_model():
    cfg = ModelConfig(
        num_layers=8, embed_dim=16, num_heads=2, ffn_mult=1.5,
        smolgen_mode="per_layer", smolgen_hidden_channels=4, smolgen_hidden_sz=16,
        smolgen_gen_sz=16, smolgen_bias_scale="layer_head", use_deepnorm=True,
        input_pos_encoding="arc_adapter", policy_embedding_mode="linear",
        categorical_head_coupled=True, policy_encoding="lc0_1858",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73285)
        actor: Any = build_model(cfg).eval()
        extra = nn.Sequential(nn.Linear(16, 384), nn.Mish(), nn.Linear(384, 16))
        inputs = torch.randn(65, 175, 8, 8)
        beta = torch.randn(16, dtype=torch.float64)
    fit = {"beta": beta.tolist(), "offset": 0.125}
    cap = []
    hook = actor.blocks[5].ffn.register_forward_pre_hook(lambda _, args: cap.append(args[0].clone()))
    expected = actor(inputs)
    hook.remove()
    scores = (cap.pop().float().mean(1).double() * beta).sum(1) + fit["offset"]
    ordered = scores.sort().values
    cut = {"threshold": float((ordered[-17] + ordered[-16]) / 2)}
    modes = ("short", "split", "concat", "route")
    with torch.inference_mode():
        models = {mode: make(actor, extra.state_dict(), fit, cut, mode) for mode in modes}
    assert not actor._inference_only
    assert all(not any(p.requires_grad for p in m.parameters()) for m in models.values())
    concat = models["concat"].blocks[5].ffn
    assert concat[0].out_features == concat[2].in_features == 408
    assert all(p.is_contiguous() for p in concat.parameters())
    assert torch.equal(concat[2].bias, actor.blocks[5].ffn[2].bias + extra[2].bias)
    routed = models["route"].blocks[5].ffn
    for amp in (False, True):
        calls, tokens = [], []
        hooks = [routed.register_forward_pre_hook(lambda _, a: cap.append(a[0].clone())),
                 routed.extra.register_forward_hook(lambda _, a, y, c=calls: c.append(len(y)))]
        hooks.extend(models[name].blocks[5].ln2.register_forward_hook(
            lambda _, a, y, key=name, out=tokens: out.append((key, y))) for name in modes)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            outputs = {mode: m(inputs) for mode, m in models.items()}
        for hook in hooks:
            hook.remove()
        features = cap.pop().float().mean(1).numpy().astype(float)
        want = (features * np.asarray(fit["beta"])).sum(1) + fit["offset"]
        score, mask = routed.audit(len(inputs))
        np.testing.assert_allclose(score.numpy(), want, atol=1e-12, rtol=1e-12)
        assert np.array_equal(mask.numpy(), want > cut["threshold"])
        assert calls == [33]
        assert len(tokens) == 4
        assert 0 < mask.sum() <= 33
        if not amp:
            assert mask.sum() == 16
        data = dict(tokens)
        for mode in modes:
            assert set(outputs[mode]) == {"policy_own", "wdl"}
            assert all(torch.isfinite(t).all() for t in outputs[mode].values())
        for name in ("policy_own", "wdl", "tokens"):
            s, w, c, y = [data[m] if name == "tokens" else outputs[m][name] for m in modes]
            if name != "tokens" and not amp:
                torch.testing.assert_close(s, expected[name], atol=0, rtol=0)
            torch.testing.assert_close(y[~mask], s[~mask], atol=0, rtol=0)
            torch.testing.assert_close(y[mask], w[mask], atol=1e-5, rtol=1e-5)
            if not amp:
                torch.testing.assert_close(c, w, atol=1e-5, rtol=1e-5)
