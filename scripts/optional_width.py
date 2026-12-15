"""Inference-only frozen-panel timing candidates. No file or device access at import.

One immutable FP32 module per serial graph cache. Use AMP externally. A routed result
is provisional until check() succeeds after draining all streams. Any fault invalidates
the whole panel, including earlier calls. Never feed provisional outputs to search.
"""
import copy
import math

import torch
from torch import nn


def capacity(n: int) -> int:
    if type(n) is not int or n < 1:
        raise ValueError("positive graph rows required")
    return n if n < 64 else (n + 1) // 2


def _finite(v):
    return bool(torch.isfinite(v).all())


def _concat(base, extra):
    # Fuse both contiguous projections once in FP32. Bias addition occurs before AMP casting.
    a, _, b = base
    c, _, d = extra
    a.weight = nn.Parameter(torch.cat((a.weight, c.weight)), requires_grad=False)
    a.bias = nn.Parameter(torch.cat((a.bias, c.bias)), requires_grad=False)
    b.weight = nn.Parameter(torch.cat((b.weight, d.weight), 1), requires_grad=False)
    b.bias = nn.Parameter(b.bias + d.bias, requires_grad=False)
    a.out_features = b.in_features = a.weight.shape[0]
    return base


class Split(nn.Module):
    def __init__(self, base, extra):
        super().__init__()
        self.base, self.extra = base, extra

    def forward(self, h):
        return self.base(h) + self.extra(h)


class Routed(Split):
    """Static capacity for frozen batches only. Spare slots are billed, never selected."""

    def __init__(self, base, extra, fit, cut, max_rows):
        super().__init__(base, extra)
        capacity(max_rows)
        beta = torch.tensor(fit["beta"], dtype=torch.float64)
        self.offset, self.threshold = float(fit["offset"]), float(cut["threshold"])
        if (beta.shape != (base[0].in_features,) or not _finite(beta)
                or not math.isfinite(self.offset) or not math.isfinite(self.threshold)):
            raise ValueError("invalid frozen fit or cutoff")
        self.max_rows = max_rows
        self.beta = nn.Buffer(beta)
        self._ids = nn.Buffer(torch.arange(max_rows))
        self._live = nn.Buffer(torch.tensor(-1))
        self._bad = nn.Buffer(torch.zeros(3, dtype=torch.bool))
        self._scores = nn.Buffer(torch.empty(max_rows, dtype=torch.float64))
        self._mask = nn.Buffer(torch.empty(max_rows, dtype=torch.bool))
        self._rows = nn.Buffer(torch.zeros((), dtype=torch.long))
        self._totals = nn.Buffer(torch.zeros(3, dtype=torch.long))

    def set_live(self, k=None):
        """For one serialized padded chunk only. None restores an all-real schedule."""
        if k is not None and (type(k) is not int or not 0 <= k <= self.max_rows):
            raise ValueError("invalid live prefix")
        self._live.fill_(-1 if k is None else k)

    def forward(self, h):
        n = h.shape[0]
        slots = capacity(n)
        if self.training or n > self.max_rows or self.beta.dtype != torch.float64:
            raise ValueError("eval only, within capacity, with FP64 routing coefficients")
        base = self.base(h)
        ids = self._ids[:n]
        # Never rank boards or use labels. Repeat the study's elementwise linear score.
        # The trunk can run under autocast. Do not downcast the dot product or cutoff.
        with torch.autocast(device_type=h.device.type, enabled=False):
            score = (h.float().mean(1).double() * self.beta).sum(1) + self.offset
            live = (self._live == -1) | (ids < self._live)
            mask = live & (score > self.threshold)
            prefix = mask.cumsum(0)
            k = prefix[-1]
            invalid = (live & ~score.isfinite()).any() | (self._live > n)
            tie = (live & (score == self.threshold)).any()
            self._bad.logical_or_(torch.stack((invalid, tie, k > slots)))
            self._scores[:n].copy_(score.masked_fill(~live, -math.inf))
            self._mask[:n].copy_(mask)
            self._rows.fill_(n)
            self._totals.add_(torch.stack((k, torch.full_like(k, slots), live.sum())))
        if slots == n:
            return torch.where(mask[:, None, None], base + self.extra(h), base)

        # Stable partition into selected rows, then spare rows in original order.
        # Every index is unique. No host read, dynamic shape or data-dependent branch.
        dest = torch.where(mask, prefix - 1, k + ids - prefix)
        idx = torch.empty_like(ids).scatter_(0, dest, ids)[:slots]
        delta = self.extra(h.index_select(0, idx))
        original = base.index_select(0, idx)
        values = torch.where((ids[:slots] < k)[:, None, None], original + delta, original)
        return base.index_copy_(0, idx, values)

    def counts(self) -> tuple[int, int, int]:
        """After draining streams return cumulative selected, executed extra and live rows.

        Subtract synchronized snapshots to exclude warm-ups. Check faults independently.
        """
        selected, executed, live = self._totals.tolist()
        return selected, executed, live

    def check(self):
        """Mandatory after stream joins, outside capture and timers. Latches never reset."""
        if not int(self._rows):
            raise ValueError("no routed forward recorded")
        bad, tie, overflow = self._bad.tolist()
        if bad or tie or overflow:
            raise ValueError(f"invalid panel: bad_score_or_prefix={bad}, tie={tie}, overflow={overflow}")

    def audit(self, n) -> tuple[torch.Tensor, torch.Tensor]:
        """After synchronization, return the last single graph's FP64 scores and mask on CPU."""
        self.check()
        if int(self._rows) != n or n < 1:
            raise ValueError("wrong final chunk size")
        scores = self._scores[:n].to("cpu", copy=True)
        selected = self._mask[:n].to("cpu", copy=True)
        if not torch.equal(selected, scores > self.threshold):
            raise ValueError("device mask disagrees with saved scores")
        return scores, selected


@torch.inference_mode(False)
@torch.no_grad()
def make(actor, branch_state, fit, cut, mode, *, max_rows=512):
    """Return a frozen clone. Pass a CPU actor and CPU branch state dict, both FP32."""
    if mode not in ("short", "split", "concat", "route"):
        raise ValueError("unknown schedule")
    if actor.training or len(actor.blocks) != 8 or any(
            p.device.type != "cpu" or p.dtype != torch.float32 for p in actor.parameters()):
        raise ValueError("need an eval CPU FP32 eight-block actor")
    net = copy.deepcopy(actor)
    net._inference_only = True
    block = net.blocks[5]
    base = block.ffn
    a, activation, b = base
    d = a.in_features
    if (block.residual_branch_scale != 0.5 or not isinstance(activation, nn.Mish)
            or a.out_features != b.in_features or a.out_features != d * 3 // 2 or b.out_features != d):
        raise ValueError("wrong actor architecture")
    if mode != "short":
        with torch.device("meta"):
            extra = nn.Sequential(nn.Linear(d, 384), nn.Mish(), nn.Linear(384, d))
        if any(t.device.type != "cpu" or t.dtype != torch.float32 or not _finite(t) for t in branch_state.values()):
            raise ValueError("invalid branch weights")
        extra.load_state_dict({k: v.detach().clone() for k, v in branch_state.items()}, strict=True, assign=True)
        if mode == "concat":
            block.ffn = _concat(base, extra)
        elif mode == "split":
            block.ffn = Split(base, extra)
        else:
            block.ffn = Routed(base, extra, fit, cut, max_rows)
    return net.eval().requires_grad_(False)
