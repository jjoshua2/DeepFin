"""Function-preserving depth growth of a ``ChessNet`` (model state and optimizer state).

A grown net computes the same function as its source, up to LayerNorm ``eps``
(on the scratch line's VE79, ``s256x8`` grown to 12 blocks after blocks 1, 3, 5,
7, over 4,096 collect rows: 6.5e-5 (raw) and 1.13e-4 (average) on the policy
logits in fp32; about 3e-14 in fp64 with every LayerNorm ``eps`` at 0, where the
construction is exact; the residual is linear in ``eps``). The construction, for ``ChessNet``'s post-norm blocks
``x = ln1(x + attn(x) * s)``, ``x = ln2(x + ffn(x) * s)``:

* a new block is inserted AFTER an existing block ``j`` (never before block 0:
  block 0's input is the embedding, not a LayerNorm output, so no block placed
  there can be the identity);
* its residual branches are zero: ``out_proj`` and ``ffn.2`` (weight and bias);
* block ``j``'s ``ln2`` gamma/beta MOVE to the new block's ``ln2``; block ``j``'s
  ``ln2`` and the new block's ``ln1`` become the identity affine. Block ``j`` then
  emits the normalised residual ``n``; the new block computes
  ``ln2(ln1(n + 0) + 0) = gamma * n + beta`` -- block ``j``'s old output;
* deepnorm's branch scale ``s = (2L)^-1/4`` depends on the layer count, so every
  OLD block's ``out_proj`` and ``ffn.2`` (weight and bias) is multiplied by
  ``k = s_old / s_new`` (read off the built models, not re-derived), keeping
  each old branch's contribution unchanged;
* per-layer leading-dimension parameters (``smolgen_layer_head_scale`` and its
  siblings) are re-indexed; the new rows keep the fresh model's init. New
  per-layer Smolgens keep the fresh init too (their bias only reaches the zeroed
  ``out_proj``). The per-layer Smolgens' shared ``gen_weight`` stays ONE storage
  holding the source's tensor.

Several new blocks after the same ``j`` form a chain: ``j`` and every chain
member but the last get the identity ``ln2``; the last carries ``j``'s gamma/beta.

The optimizer transform keeps every surviving parameter's moments under its new
name; for the ``k``-scaled tensors ``exp_avg /= k`` and ``exp_avg_sq /= k**2``
(their gradient scales by ``1/k``); the moved ``ln2`` moments move with the
values; per-layer rows are re-indexed with zero moments in the new rows; every
new parameter (and the predecessor's identity ``ln2``) has no state, so the
optimizer starts it at step 0.

Everything else is refused, never approximated: a target spec that differs from
the source in anything but ``num_layers``; per-layer width or FFN schedules; a
block structure that is not the one above; unknown or missing state keys; a
broken ``gen_weight`` tie; optimizer state other than Adam-family moments.
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

#: Parameters whose leading dimension is the layer index (one row per block).
PER_LAYER_ROW_PARAMS = (
    "smolgen_layer_scale",
    "smolgen_layer_head_scale",
    "arc_attention_weight",
    "dynamic_relation_weight",
)
#: Block tensors forming each residual branch's output projection: zeroed in a
#: new block, multiplied by ``k`` in an old one.
BRANCH_OUTPUT_SUFFIXES = ("out_proj.weight", "out_proj.bias", "ffn.2.weight", "ffn.2.bias")
_IDENTITY_LN = {"weight": 1.0, "bias": 0.0}
_LAYERED_RE = re.compile(r"^(blocks|layer_smolgens)\.(\d+)\.(.+)$")
_GEN_WEIGHT_RE = re.compile(r"^layer_smolgens\.\d+\.gen_weight\.weight$")
#: The optimizer state keys this transform understands (NAdam / AdamW).
ADAM_STATE_KEYS = frozenset({"step", "exp_avg", "exp_avg_sq", "mu_product"})
_MOMENT_KEYS = ("exp_avg", "exp_avg_sq")


class GrowError(ValueError):
    """A growth request this module refuses (never a silent fallback)."""


def require_finite(tensors: dict[str, Any], label: str) -> None:
    """Refuse a NaN or an infinity in any tensor of ``tensors`` (a state dict, or one optimizer slot)."""
    bad = sorted(k for k, v in tensors.items()
                 if torch.is_tensor(v) and v.is_floating_point() and not bool(torch.isfinite(v).all()))
    if bad:
        raise GrowError(f"{label} holds non-finite values in {bad[:8]} ({len(bad)} tensors)")


@dataclass(frozen=True)
class GrowPlan:
    """Where the new blocks go. ``insert_after`` holds OLD block indices, sorted;
    a repeated index inserts a chain of new blocks after that block."""

    old_layers: int
    insert_after: tuple[int, ...]

    @property
    def new_layers(self) -> int:
        return self.old_layers + len(self.insert_after)

    def old_to_new(self) -> dict[int, int]:
        out, n = {}, 0
        for j in range(self.old_layers):
            out[j] = n
            n += 1 + self.insert_after.count(j)
        return out

    def chains(self) -> dict[int, tuple[int, ...]]:
        """Old block j -> the new indices of the blocks inserted after it, in order."""
        o2n = self.old_to_new()
        return {j: tuple(o2n[j] + 1 + i for i in range(self.insert_after.count(j)))
                for j in sorted(set(self.insert_after))}

    def new_block_indices(self) -> tuple[int, ...]:
        return tuple(i for c in self.chains().values() for i in c)

    def new_to_old(self) -> dict[int, int]:
        return {n: o for o, n in self.old_to_new().items()}


def plan_growth(old_layers: int, insert_after: list[int] | tuple[int, ...]) -> GrowPlan:
    if int(old_layers) < 1:
        raise GrowError(f"the source has {old_layers} blocks; nothing to grow")
    pos = tuple(sorted(int(p) for p in insert_after))
    if not pos:
        raise GrowError("no insertion positions: the grown net would be the source")
    bad = [p for p in pos if p < 0 or p >= int(old_layers)]
    if bad:
        raise GrowError(
            f"insertion positions {bad} are outside 0..{int(old_layers) - 1}. A position is the OLD block a new "
            "block follows; nothing can go before block 0 (its input is the embedding, not a LayerNorm output, "
            "so no inserted block there is the identity)")
    return GrowPlan(old_layers=int(old_layers), insert_after=pos)


# ---------------------------------------------------------------------------------------------------------------------
# configs and structure
# ---------------------------------------------------------------------------------------------------------------------

def check_configs(source_cfg: Any, target_cfg: Any, plan: GrowPlan) -> None:
    """Refuse unless target == source with ONLY ``num_layers`` = source + len(positions)."""
    src, tgt = dataclasses.asdict(source_cfg), dataclasses.asdict(target_cfg)
    if "loop_passes" in src or "loop_passes" in tgt:
        raise GrowError("growth cannot remap a tied loop segment")
    if "trunk_parts" in src or "trunk_parts" in tgt:
        raise GrowError("growth is not defined for a net with trunk_parts")
    if src.get("kind") != "transformer":
        raise GrowError(f"only a transformer ChessNet can grow, not kind={src.get('kind')!r}")
    if int(src["num_layers"]) != plan.old_layers:
        raise GrowError(f"the plan is for {plan.old_layers} blocks, the source spec has {src['num_layers']}")
    if int(tgt["num_layers"]) != plan.new_layers:
        raise GrowError(f"the target spec has {tgt['num_layers']} blocks; {plan.old_layers} + {len(plan.insert_after)} "
                        f"insertions make {plan.new_layers}")
    diff = sorted(k for k in src if k != "num_layers" and src[k] != tgt.get(k))
    if diff or set(src) != set(tgt):
        raise GrowError(f"the target spec differs from the source in more than depth: "
                        f"{ {k: (src.get(k), tgt.get(k)) for k in diff} }")
    for k in ("embed_dim_by_layer", "ffn_mult_by_layer"):
        if src.get(k) is not None:
            raise GrowError(f"{k} is set: a per-layer schedule has no defined value for an inserted block")


def _blocks(model: nn.Module) -> list[Any]:
    blocks = getattr(model, "blocks", None)
    if not isinstance(blocks, nn.ModuleList):
        raise GrowError(f"{type(model).__name__} has no block list")
    return list(blocks)


def check_structure(model: nn.Module) -> None:
    """Refuse a block structure the construction is not exact for."""
    from chess_anti_engine.model.transformer import ChessNet, TransformerBlock, TrunkPartsTransformerConfig

    if not isinstance(model, ChessNet):
        raise GrowError(f"only ChessNet can grow, not {type(model).__name__}")
    if model.loop_gates is not None:
        raise GrowError("growth cannot remap a tied loop segment")
    if isinstance(model.cfg, TrunkPartsTransformerConfig):
        raise GrowError("growth is not defined for a net with trunk_parts")
    adapters: Any = getattr(model, "width_adapters", ())
    if any(not isinstance(a, nn.Identity) for a in adapters):
        raise GrowError("the trunk has width adapters: growth needs one uniform width")
    scales = set()
    for i, blk in enumerate(_blocks(model)):
        if type(blk) is not TransformerBlock:
            raise GrowError(f"block {i} is a {type(blk).__name__}, not the post-norm TransformerBlock")
        lns: tuple[Any, ...] = (blk.ln1, blk.ln2)
        if not all(type(ln) is nn.LayerNorm and ln.elementwise_affine and getattr(ln, "bias", None) is not None
                   for ln in lns):
            raise GrowError(f"block {i}: ln1/ln2 must be affine nn.LayerNorm with a bias")
        ffn: Any = blk.ffn
        if not (len(ffn) == 3 and type(ffn[0]) is nn.Linear and type(ffn[2]) is nn.Linear
                and ffn[2].bias is not None):
            raise GrowError(f"block {i}: ffn must be Sequential(Linear, act, Linear with bias)")
        out_proj: Any = blk.out_proj
        if not (type(out_proj) is nn.Linear and getattr(out_proj, "bias", None) is not None):
            raise GrowError(f"block {i}: out_proj must be a Linear with a bias")
        scales.add(float(blk.residual_branch_scale))
    if len(scales) != 1:
        raise GrowError(f"blocks carry different residual branch scales {sorted(scales)}")


def branch_scale(model: nn.Module) -> float:
    return float(_blocks(model)[0].residual_branch_scale)


def build_fresh(cfg: Any, seed: int) -> nn.Module:
    """The target model's fresh init, reproducible from ``seed`` (global RNG untouched)."""
    from chess_anti_engine.model import build_model

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return build_model(cfg)


# ---------------------------------------------------------------------------------------------------------------------
# model state
# ---------------------------------------------------------------------------------------------------------------------

def _tied_gen_keys(state: dict[str, Any]) -> list[str]:
    return sorted((k for k in state if _GEN_WEIGHT_RE.match(k)), key=lambda k: int(k.split(".")[1]))


def grow_model_state(source_state: dict[str, torch.Tensor], source_model: nn.Module, target_model: nn.Module,
                     plan: GrowPlan) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """The grown state dict (for ``target_model``, which supplies the fresh init) and a report.

    ``source_model`` is a model of the source spec, used only for its key set and
    branch scale; ``source_state`` must hold exactly its keys, with its shapes."""
    check_structure(source_model)
    check_structure(target_model)
    if len(_blocks(source_model)) != plan.old_layers or len(_blocks(target_model)) != plan.new_layers:
        raise GrowError("the models' block counts do not match the plan")
    want = source_model.state_dict()
    missing, extra = sorted(set(want) - set(source_state)), sorted(set(source_state) - set(want))
    if missing or extra:
        raise GrowError(f"the source state does not match the source spec: missing {missing[:8]}, "
                        f"unknown {extra[:8]} ({len(missing)} / {len(extra)})")
    shapes = [k for k in want if tuple(want[k].shape) != tuple(source_state[k].shape)]
    if shapes:
        raise GrowError(f"the source state's shapes differ from the source spec at {shapes[:8]}")
    require_finite(source_state, "the source state")

    k = branch_scale(source_model) / branch_scale(target_model)
    o2n = plan.old_to_new()
    fresh = {name: t.detach().clone() for name, t in target_model.state_dict().items()}
    out: dict[str, torch.Tensor] = {}
    rows: list[str] = []
    for key, val in source_state.items():
        val = val.detach().clone()
        m = _LAYERED_RE.match(key)
        if m:
            kind, idx, rest = m.group(1), int(m.group(2)), m.group(3)
            if kind == "blocks" and rest in BRANCH_OUTPUT_SUFFIXES:
                val = val * k
            out[f"{kind}.{o2n[idx]}.{rest}"] = val
        elif key in PER_LAYER_ROW_PARAMS:
            if val.shape[0] != plan.old_layers:
                raise GrowError(f"{key} has leading dimension {val.shape[0]}, not the {plan.old_layers} layers")
            grown = fresh[key].clone()
            for j in range(plan.old_layers):
                grown[o2n[j]] = val[j]
            out[key] = grown
            rows.append(key)
        else:
            out[key] = val
    # The shared generator: every per-layer slot holds the source's ONE tensor.
    tied = _tied_gen_keys(source_state)
    if tied:
        ref = source_state[tied[0]]
        if not all(torch.equal(source_state[t], ref) for t in tied):
            raise GrowError("the source's per-layer gen_weight slots disagree: the tie is broken")
        for t in _tied_gen_keys(fresh):
            out[t] = ref.detach().clone()
    new_blocks = plan.new_block_indices()
    for j, chain in plan.chains().items():
        pred = o2n[j]
        carrier = chain[-1]
        for p in ("weight", "bias"):
            out[f"blocks.{carrier}.ln2.{p}"] = out[f"blocks.{pred}.ln2.{p}"].clone()
            out[f"blocks.{pred}.ln2.{p}"] = torch.full_like(out[f"blocks.{pred}.ln2.{p}"], _IDENTITY_LN[p])
    for n in new_blocks:
        for name, t in fresh.items():
            if name.startswith((f"blocks.{n}.", f"layer_smolgens.{n}.")):
                out.setdefault(name, t.clone())  # the carrier's ln2 and the tied generator are already set
        for suffix in BRANCH_OUTPUT_SUFFIXES:
            out[f"blocks.{n}.{suffix}"] = torch.zeros_like(fresh[f"blocks.{n}.{suffix}"])
        for p in ("weight", "bias"):
            out[f"blocks.{n}.ln1.{p}"] = torch.full_like(fresh[f"blocks.{n}.ln1.{p}"], _IDENTITY_LN[p])
    # A chain's members before its carrier pass the normalised residual on: identity ln2.
    for chain in plan.chains().values():
        for n in chain[:-1]:
            for p in ("weight", "bias"):
                out[f"blocks.{n}.ln2.{p}"] = torch.full_like(fresh[f"blocks.{n}.ln2.{p}"], _IDENTITY_LN[p])
    missing, extra = sorted(set(fresh) - set(out)), sorted(set(out) - set(fresh))
    if missing or extra:
        raise GrowError(f"internal: grown state does not cover the target (missing {missing[:8]}, extra {extra[:8]})")
    for name, t in out.items():
        if tuple(t.shape) != tuple(fresh[name].shape):
            raise GrowError(f"internal: {name} has shape {tuple(t.shape)}, the target {tuple(fresh[name].shape)}")
        out[name] = t.to(dtype=fresh[name].dtype)
    report = {
        "k_branch_rescale": k,
        "branch_scale_source": branch_scale(source_model),
        "branch_scale_target": branch_scale(target_model),
        "insert_after": list(plan.insert_after),
        "old_to_new": {str(o): n for o, n in o2n.items()},
        "new_blocks": list(new_blocks),
        "ln2_moved": {str(o2n[j]): chain[-1] for j, chain in plan.chains().items()},
        "row_params": rows,
        "tied_gen_weight_slots": len(_tied_gen_keys(out)),
    }
    return out, report


# ---------------------------------------------------------------------------------------------------------------------
# optimizer state
# ---------------------------------------------------------------------------------------------------------------------

def source_param_for(target_name: str, plan: GrowPlan, source_names: set[str]) -> tuple[str | None, str]:
    """(source parameter name or None, action) for one TARGET parameter.

    Actions: ``mapped`` (state copied), ``rescaled`` (copied, moments divided by k / k**2),
    ``moved_ln2`` (the predecessor's ln2 state, now on the carrier), ``rows`` (per-layer rows
    re-indexed), ``fresh`` (no state: a new parameter, or a predecessor's identity ln2)."""
    n2o = plan.new_to_old()
    new_blocks = set(plan.new_block_indices())
    carriers = {chain[-1]: j for j, chain in plan.chains().items()}
    predecessors = {plan.old_to_new()[j] for j in plan.chains()}
    if target_name in PER_LAYER_ROW_PARAMS:
        return target_name, "rows"
    if _GEN_WEIGHT_RE.match(target_name):
        tied = [s for s in source_names if _GEN_WEIGHT_RE.match(s)]
        if len(tied) != 1:
            raise GrowError(f"the source optimizer names {len(tied)} gen_weight slots, not the one tied tensor")
        return tied[0], "mapped"
    m = _LAYERED_RE.match(target_name)
    if not m:
        return target_name, "mapped"
    kind, idx, rest = m.group(1), int(m.group(2)), m.group(3)
    if kind == "blocks" and idx in carriers and rest.startswith("ln2."):
        return f"blocks.{carriers[idx]}.{rest}", "moved_ln2"
    if idx in new_blocks:
        return None, "fresh"
    if kind == "blocks" and idx in predecessors and rest.startswith("ln2."):
        return None, "fresh"
    src = f"{kind}.{n2o[idx]}.{rest}"
    if kind == "blocks" and rest in BRANCH_OUTPUT_SUFFIXES:
        return src, "rescaled"
    return src, "mapped"


def grow_optimizer_state(source_opt: dict[str, Any], source_names: list[str], target_names: list[str],
                         target_group_sizes: list[int], plan: GrowPlan, k: float,
                         target_shapes: dict[str, tuple[int, ...]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The grown optimizer ``state_dict`` in the target's slot order, and a report of what each slot got.

    ``source_names`` / ``target_names`` are the Trainers' ``_optimizer_param_names()`` (the
    ``opt_param_names`` a checkpoint records); ``target_group_sizes`` the target's group sizes.
    The source's per-group hyperparameters are kept verbatim."""
    groups = source_opt.get("param_groups") or []
    state = source_opt.get("state") or {}
    sizes = [len(g["params"]) for g in groups]
    if sum(sizes) != len(source_names):
        raise GrowError(f"the source optimizer's groups hold {sum(sizes)} slots, its names {len(source_names)}")
    if len(target_group_sizes) != len(groups) or sum(target_group_sizes) != len(target_names):
        raise GrowError(f"the target's optimizer groups {target_group_sizes} do not match the source's {sizes}")
    if len(set(source_names)) != len(source_names) or len(set(target_names)) != len(target_names):
        raise GrowError("optimizer parameter names are not unique")
    src_slot = {n: i for i, n in enumerate(source_names)}
    src_group = {n: gi for gi, g in enumerate(groups) for n in (source_names[i] for i in g["params"])}
    tgt_group, base = {}, 0
    for gi, s in enumerate(target_group_sizes):
        for n in target_names[base:base + s]:
            tgt_group[n] = gi
        base += s
    for slot, st in state.items():
        require_finite(st, f"optimizer slot {slot} ({source_names[int(slot)]})")
        unknown = set(st) - ADAM_STATE_KEYS
        if unknown:
            raise GrowError(f"optimizer slot {slot} ({source_names[int(slot)]}) holds state {sorted(unknown)}: only "
                            "Adam-family moments (NAdamW / AdamW) can be grown")
    out_state: dict[int, dict[str, Any]] = {}
    report: dict[str, list[str]] = {"mapped": [], "rescaled": [], "moved_ln2": [], "rows": [], "fresh": [],
                                    "no_source_state": []}
    used: set[str] = set()
    o2n = plan.old_to_new()
    for ti, name in enumerate(target_names):
        src, action = source_param_for(name, plan, set(source_names))
        if src is None:
            report["fresh"].append(name)
            continue
        if src not in src_slot:
            raise GrowError(f"target parameter {name} maps to {src}, which the source optimizer does not hold")
        if src_group[src] != tgt_group[name]:
            raise GrowError(f"{name} sits in optimizer group {tgt_group[name]}, its source {src} in {src_group[src]}")
        used.add(src)
        st = state.get(src_slot[src], state.get(str(src_slot[src])))
        if st is None:
            report["no_source_state"].append(name)
            continue
        new = {key: (v.detach().clone() if torch.is_tensor(v) else v) for key, v in st.items()}
        if action == "rescaled":
            new["exp_avg"] = new["exp_avg"] / k
            new["exp_avg_sq"] = new["exp_avg_sq"] / (k * k)
        elif action == "rows":
            for key in _MOMENT_KEYS:
                old = new[key]
                grown = torch.zeros(target_shapes[name], dtype=old.dtype, device=old.device)
                for j in range(plan.old_layers):
                    grown[o2n[j]] = old[j]
                new[key] = grown
        for key in _MOMENT_KEYS:
            if key in new and tuple(new[key].shape) != tuple(target_shapes[name]):
                raise GrowError(f"{name}: {key} has shape {tuple(new[key].shape)}, the parameter "
                                f"{tuple(target_shapes[name])}")
        out_state[ti] = new
        report[action].append(name)
    # Every source slot is accounted for: carried, or (the predecessor ln2 moved away) re-homed.
    dropped = sorted(set(source_names) - used)
    if dropped:
        raise GrowError(f"source optimizer slots with no target: {dropped[:8]}")
    out_groups, base = [], 0
    for g, s in zip(groups, target_group_sizes, strict=True):
        out_groups.append({**{key: v for key, v in g.items() if key != "params"}, "params": list(range(base, base + s))})
        base += s
    return {"state": out_state, "param_groups": out_groups}, report


# ---------------------------------------------------------------------------------------------------------------------
# exactness
# ---------------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def max_output_difference(a: nn.Module, b: nn.Module, x: torch.Tensor, *, batch: int = 256) -> dict[str, float]:
    """Max |a(x) - b(x)| per output head, both models in eval mode (in the models' dtype)."""
    out: dict[str, float] = {}
    a_was, b_was = a.training, b.training
    a.eval()
    b.eval()
    try:
        dtype = next(a.parameters()).dtype
        for i in range(0, x.shape[0], batch):
            xb = x[i:i + batch].to(dtype=dtype)
            oa, ob = a(xb), b(xb)
            if set(oa) != set(ob):
                raise GrowError(f"the models emit different heads: {sorted(set(oa) ^ set(ob))}")
            for key in oa:
                # torch's max propagates NaN (and inf - inf is NaN), but Python's does not: ``max(0.0, nan)`` is
                # 0.0. Keep a NaN once seen, so ``worst`` reads it as infinite.
                d = float((oa[key].double() - ob[key].double()).abs().max())
                prev = out.get(key, 0.0)
                out[key] = float("nan") if (d != d or prev != prev) else max(prev, d)
    finally:
        a.train(a_was)
        b.train(b_was)
    return out


def _exact_copy(m: nn.Module) -> nn.Module:
    import copy

    c = copy.deepcopy(m).double()
    for mod in c.modules():
        if isinstance(mod, nn.LayerNorm):
            mod.eps = 0.0
    return c


def exact_regrow(source: nn.Module, fresh_target: nn.Module,
                 plan: GrowPlan) -> tuple[nn.Module, nn.Module, dict[str, torch.Tensor]]:
    """The grow redone on fp64 copies (every LayerNorm ``eps`` 0): (source64, grown64, grown64's state)."""
    src, tgt = _exact_copy(source), _exact_copy(fresh_target)
    state, _ = grow_model_state(src.state_dict(), src, tgt, plan)
    tgt.load_state_dict(state, strict=True)
    return src, tgt, state


def construction_difference(source: nn.Module, fresh_target: nn.Module, plan: GrowPlan, x: torch.Tensor,
                            *, batch: int = 256) -> dict[str, float]:
    """The construction's own error: ``source`` grown into ``fresh_target`` (a fresh target-spec model) on fp64
    copies, both with every LayerNorm ``eps`` at 0, where the construction is exact. A correct grow reads about
    1e-14; a defect 1e-3 or more. (An fp32 grow adds fp32 rounding of the k-scaled weights and the eps residual;
    ``max_output_difference`` on the fp32 nets measures those.)"""
    src, tgt, _ = exact_regrow(source, fresh_target, plan)
    return max_output_difference(src, tgt, x.double(), batch=batch)


def state_deviation(written: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> tuple[float, str]:
    """Largest relative deviation of ``written`` from ``expected`` (same keys; |w - e| / |e|, and |w| where e == 0),
    with the key it occurs at. Non-finite values count as infinite. Refuses differing key sets or shapes."""
    if set(written) != set(expected):
        raise GrowError(f"written state keys differ from the expected: {sorted(set(written) ^ set(expected))[:8]}")
    worst_v, worst_k = 0.0, ""
    for k, e in expected.items():
        w = written[k]
        if tuple(w.shape) != tuple(e.shape):
            raise GrowError(f"written {k} has shape {tuple(w.shape)}, expected {tuple(e.shape)}")
        if not w.is_floating_point():
            v = 0.0 if torch.equal(w, e.to(w.dtype)) else float("inf")
        else:
            wd, ed = w.double(), e.double()
            if not bool(torch.isfinite(wd).all()):
                v = float("inf")
            else:
                den = ed.abs()
                v = float(torch.where(den > 0, (wd - ed).abs() / den.clamp_min(1e-300), wd.abs()).max()) if wd.numel() else 0.0
        if v > worst_v or not worst_k:
            worst_v, worst_k = v, k
    return worst_v, worst_k


def worst(diff: dict[str, float]) -> float:
    """The largest difference, with NaN as infinitely large (``nan > tol`` is False)."""
    return max((float("inf") if d != d else d) for d in diff.values())
