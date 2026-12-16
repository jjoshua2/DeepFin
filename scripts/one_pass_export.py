"""V1P inference-only export. The caller authenticates the selected VTP averages.

The only changes to T are the Q247 v20 architecture header and removal of
loop_gates. Verify by re-deriving the entire file under the same CPU build and
by exercising both actors through the Stockfish match loader. No trainer state.
"""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
from typing import Any, cast

import torch

from chess_anti_engine.model import infer_input_planes
from chess_anti_engine.model.transformer import ChessNet
from chess_anti_engine.uci.model_loader import load_model_from_checkpoint

Q247_SHA256 = "591c7a755dad64011c6d8cefb66dd172dde899a9fe78d67a6400cec932c9f4a5"
_GATE = "loop_gates"
_ONCE = list(range(8))
_TWICE = [0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7]


def _need(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(f"V1P: {why}")


def _read(path: Path, digest: str) -> dict:
    _need(path.is_file() and path.resolve(strict=True) == path.absolute(), "missing or linked actor")
    data = path.read_bytes()
    _need(hashlib.sha256(data).hexdigest() == digest, "actor digest")
    obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    _need(type(obj) is dict and obj.keys() == {"model", "arch"} and type(obj["arch"]) is dict
          and type(obj["model"]) is dict, "average schema")
    return obj


def _actor(path: Path, state: dict) -> ChessNet:
    net = cast(ChessNet, load_model_from_checkpoint(path, device="cpu", require_complete=True))
    live = net.state_dict()
    _need(live.keys() == state.keys(), "unexpected model keys")
    # Match every weight and buffer, including the shared Smolgen alias groups.
    old: dict[int, str] = {}
    new: dict[int, str] = {}
    for key, value in live.items():
        t = state[key]
        _need(type(t) is torch.Tensor and t.dtype == value.dtype and t.is_contiguous() and not t.is_neg()
              and t.untyped_storage().nbytes() == t.numel() * t.element_size()
              and bool(torch.isfinite(t).all()) and torch.equal(t, value), f"bad tensor {key}")
        _need(old.setdefault(t.data_ptr(), key) == new.setdefault(value.data_ptr(), key), f"alias {key}")
    return net


def _probe(net: ChessNet, x: torch.Tensor, expected: list[int], **kwargs: int) -> dict:
    visits: list[int] = []
    indices = {block: i for i, block in enumerate(net.blocks)}

    def visit(block: torch.nn.Module, _args: tuple) -> None:
        visits.append(indices[block])

    hooks = [block.register_forward_pre_hook(visit) for block in net.blocks]
    try:
        out = net(x, **kwargs)
    finally:
        for hook in hooks:
            hook.remove()
    _need(visits == expected, "wrong block traversal")
    _need({"policy_own", "wdl"} <= out.keys() and all(bool(torch.isfinite(v).all()) for v in out.values()),
          "missing or nonfinite output")
    return out


def export(src: Path, sha256: str, base: Path, dest: Path, *, create: bool) -> dict[str, Any]:
    """Create once or verify independently. Parent supplies a fresh private directory."""
    _need(torch.version.cuda is None and torch.version.hip is None, "CPU torch required")
    _need(type(create) is bool and dest.parent.resolve(strict=True) == dest.parent.absolute()
          and not dest.is_symlink() and dest.absolute() not in (src.absolute(), base.absolute()), "destination")
    arch = _read(base, Q247_SHA256)["arch"]
    avg = _read(src, sha256)
    wanted = dict(arch, _schema_version=21, loop_start=2, loop_length=4, loop_passes=2)
    header = avg["arch"]
    _need(arch["_schema_version"] == 20 and arch["num_layers"] == 8 and header == wanted
          and all(type(header[k]) is type(v) for k, v in wanted.items()), "wrong T architecture")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"), torch.inference_mode():
        tied = _actor(src, avg["model"])
        weights = avg["model"].copy()
        gate = float(weights.pop(_GATE).item())
        data = io.BytesIO()
        torch.save({"model": weights, "arch": arch}, data)
        digest = hashlib.sha256(data.getbuffer()).hexdigest()
        if create:
            with dest.open("xb") as f:
                f.write(data.getbuffer())
                f.flush()
                os.fsync(f.fileno())
        saved = _read(dest, digest)
        _need(saved["arch"] == arch, "export architecture")
        plain = _actor(dest, weights)
        x = torch.rand((2, infer_input_planes(arch["input_extra_features"]), 8, 8),
                       generator=torch.Generator().manual_seed(20261216))
        _probe(tied, x, _TWICE)
        one = _probe(tied, x, _ONCE, eval_passes=1)
        out = _probe(plain, x, _ONCE)
        _need(out.keys() == one.keys() and all(torch.equal(out[k], v) for k, v in one.items()),
              "one-pass output mismatch")
    return {"sha256": digest, "source_sha256": sha256, "base_sha256": Q247_SHA256, "gate": gate,
            "weights": len(weights), "heads": sorted(one), "batch": len(x), "torch": str(torch.__version__),
            "source_blocks": _TWICE.copy(), "override_blocks": _ONCE.copy(), "export_blocks": _ONCE.copy()}
