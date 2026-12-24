"""The search network of self-play written for speed: the same network in fp16, with fewer kernels.

``FastForward`` is built from a loaded ``ChessNet`` and holds nothing but its own weights: the relation term is folded
into the smolgen weights, q, k and v come out of one product, the input's gate and position terms are one kernel, the
policy's temperature is in q's weights. fp16 has 11 significant bits where today's bf16 has 8, and its range (65,504) is
far above anything in the net. In exact arithmetic it gives the outputs of the original (``dtype=torch.float32`` shows
it). It is made to be compiled (``simple_rl/compiled_forward.py``); as captured CUDA graphs in fp16 it launches slowly.

Measured in docs/experiments/2026-12-23-faster-self-play-forward.md and 2026-12-24-compiled-forward.md, as ``lean16``.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def refuse_other_designs(model: Any) -> None:
    """Raise unless ``model`` has the design that ``FastForward`` writes out: a part it does not know would be left out.
    (What this list does not know either shows in the collect's comparison with the net's own answers.)"""
    c = model.cfg
    bad = [name for name, ok in {
        "one smolgen a block": model.layer_smolgens is not None and c.smolgen_mode == "per_layer" and c.smolgen_pooling == "flatten",
        "bias norm and scale": (c.smolgen_bias_norm, c.smolgen_bias_scale) == ("center_rms", "layer_head"),
        "plain relation term": (c.smolgen_relation_norm, c.smolgen_relation_coeff_norm, c.smolgen_relation_scale) == ("none", "none", "none"),
        "split q, k, v": c.qkv_projection == "split" and not c.use_qk_rmsnorm and not c.use_nla,
        "no dynamic or phase parts": not (c.use_dynamic_relations or c.phase_smolgen or model.phase_output_adapter is not None),
        "without trunk parts (utils.architecture.TrunkParts)": getattr(c, "trunk_parts", None) is None,
        "no repeated blocks, no width adapters": model.loop_gates is None
        and all(isinstance(m, nn.Identity) for m in model.width_adapters),
        "input: linear, gates, position adapter": model.input_pos_encoding == "arc_adapter" and model.global_board_preprocess is None
        and model.square_embed_gate_mul_raw is None and model.square_embed_gate_add is None,
        "no other bias": model.arc_attention_weight is None and model.dynamic_relation_weight is None and model.policy_relation_weight is None,
        "linear policy embedding": model.policy_embedding is not None and model.policy_embedding_mode == "linear",
        "search heads only": model._inference_only is True,
    }.items() if not ok]
    if bad:
        raise ValueError("the fast forward is written for another design than this net's: not " + "; not ".join(bad))


def _folded(s: Any) -> torch.Tensor:
    """Smolgen's last weight with its relation term in it: gen(h) + relation(h) @ basis = h @ (gen + relation^T basis)^T."""
    w = s.gen_weight.weight.float()
    return w if s.relation_weight is None else w + s._buffers["relation_basis_flat"].to(w).t() @ s.relation_weight.weight.float()


def _where_moves_are(head: Any) -> torch.Tensor:
    """For each of the 1,858 moves its place among the 64 x 64 from-to scores and, behind them, the 64 x 9 underpromotions."""
    full = head.compact_to_full
    square, plane = full // 73, full % 73
    if not (bool(head.to_valid[square[plane < 64], plane[plane < 64]].all()) and bool(head.promo_from[square[plane >= 64]].all())):
        raise ValueError("the policy head's table of moves is not the one that the fast forward gathers from")
    return torch.where(plane < 64, square * 64 + head.to_sq[square, plane.clamp(max=63)], 4096 + square * 9 + plane - 64)


class FastForward(nn.Module):
    """``model``'s policy_own and wdl, computed in ``dtype`` (autocast has no part in it). See the module's docstring."""

    def __init__(self, model: Any, *, dtype: torch.dtype = torch.float16) -> None:
        super().__init__()
        refuse_other_designs(model)
        self._inference_only = True
        # What the evaluator and the encoders read off a net.
        self.input_extra_features = model.input_extra_features
        self.input_history_encoding = model.input_history_encoding
        self.dtype = dtype
        self.width = int(model.embed.out_features)
        self.parts = [(int(s.gen_sz), int(blk.num_heads), int(blk.head_dim), float(blk.residual_branch_scale))
                      for s, blk in zip(model.layer_smolgens, model.blocks, strict=True)]
        self.weights = nn.ParameterDict()
        with torch.no_grad():
            self._take(model)
            self.source = nn.Buffer(_where_moves_are(model.policy_own).to(model.embed.weight.device), persistent=False)
        self.eval()

    def _put(self, name: str, value: torch.Tensor) -> None:
        self.weights[name] = nn.Parameter(value.detach().to(dtype=self.dtype, copy=True), requires_grad=False)

    def _linear(self, name: str, m: Any, factor: float | torch.Tensor = 1.0) -> None:
        self._put(name + "_w", m.weight.float() * factor)
        if m.bias is not None:
            self._put(name + "_b", m.bias.float() * factor)

    def _norm(self, name: str, m: Any) -> None:
        if m.eps != 1e-5:
            raise ValueError(f"the fast forward divides with 1e-5 in its norms, this net with {m.eps}")
        self._linear(name, m)

    def _take(self, model: Any) -> None:
        where = model.embed.weight.device
        self._linear("embed", model.embed)
        self._put("gate", F.softplus(model._embed_gate_mul_raw.float()))
        self._put("add", model.embed_gate_add.float() + model.pos_adapter(model._buffers["arc_pos_encoding"].float().to(where))[0])
        for i, (s, blk) in enumerate(zip(model.layer_smolgens, model.blocks, strict=True)):
            for part in ("compress", "dense1", "dense2"):
                self._linear(f"{part}{i}", getattr(s, part))
            self._norm(f"sn1_{i}", s.ln1)
            self._norm(f"sn2_{i}", s.ln2)
            self._put(f"gen{i}", _folded(s))
            self._put(f"scale{i}", model.smolgen_layer_head_scale[i].float().view(1, -1, 1, 1))
            three = (blk.q_proj, blk.k_proj, blk.v_proj)
            self._put(f"qkv{i}_w", torch.cat([p.weight for p in three]))
            self._put(f"qkv{i}_b", torch.cat([p.bias for p in three]))
            self._linear(f"out{i}", blk.out_proj)
            self._linear(f"up{i}", blk.ffn[0])
            self._linear(f"down{i}", blk.ffn[2])
            self._norm(f"n1_{i}", blk.ln1)
            self._norm(f"n2_{i}", blk.ln2)
        head, value = model.policy_own, model.value_wdl
        self._linear("pol", model.policy_embedding)
        self._linear("pq", head.q, head.scale * float(torch.exp(head.log_temp.float())))  # the score's factor, in q's weights
        self._linear("pk", head.k)
        self._linear("promo", head.underpromo)
        self._linear("vt", value.token_proj)
        self._linear("v1", value.net[0])
        self._linear("v2", value.net[2])

    def _lin(self, name: str, h: torch.Tensor) -> torch.Tensor:
        return F.linear(h, self.weights[name + "_w"], self.weights[name + "_b"])

    def _ln(self, name: str, h: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(h, h.shape[-1:], self.weights[name + "_w"], self.weights[name + "_b"], 1e-5)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.autocast(x.device.type, enabled=False):
            w, b, lin, ln = self.weights, x.shape[0], self._lin, self._ln
            t = torch.empty((b, 64, x.shape[1]), dtype=self.dtype, device=x.device).copy_(x.view(b, -1, 64).transpose(1, 2))
            t = torch.addcmul(w["add"], F.mish(F.linear(t, w["embed_w"], w["embed_b"])), w["gate"])
            for i, (gen_sz, n, d, branch) in enumerate(self.parts):
                h = ln(f"sn1_{i}", F.silu(lin(f"dense1{i}", F.linear(t, w[f"compress{i}_w"]).flatten(1))))
                h = ln(f"sn2_{i}", F.silu(lin(f"dense2{i}", h)))
                bias = F.layer_norm(F.linear(h.view(b, n, gen_sz), w[f"gen{i}"]).view(b, n, 64, 64), (64,), None, None, 1e-6) * w[f"scale{i}"]
                q, k, v = lin(f"qkv{i}", t).view(b, 64, 3, n, d).permute(2, 0, 3, 1, 4).unbind(0)
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(b, 64, self.width)
                t = ln(f"n1_{i}", torch.add(t, lin(f"out{i}", a), alpha=branch))
                t = ln(f"n2_{i}", torch.add(t, lin(f"down{i}", F.mish(lin(f"up{i}", t))), alpha=branch))
            p = lin("pol", t)
            moves = torch.bmm(lin("pq", p), lin("pk", p).transpose(1, 2))
            logits = torch.cat((moves.flatten(1), lin("promo", p).flatten(1)), 1).index_select(1, self.source).float()
            wdl = lin("v2", F.mish(lin("v1", F.mish(lin("vt", t)).flatten(1)))).float()
        return {"policy_own": logits, "wdl": wdl}
