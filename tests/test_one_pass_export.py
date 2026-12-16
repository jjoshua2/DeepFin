"""V1P inverse conversion through the actual inference loader on tiny CPU actors."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from chess_anti_engine.model import ModelConfig, TiedPassModelConfig, build_model, checkpoint_arch
from scripts import one_pass_export as op


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _fixture(root: Path) -> tuple[Path, Path, Path]:
    base, src, dest = root / "base.pt", root / "source.pt", root / "dest.pt"
    cfg = ModelConfig(num_layers=8, embed_dim=16, num_heads=2, ffn_mult=1.5, smolgen_mode="per_layer",
                      smolgen_hidden_channels=4, smolgen_hidden_sz=16, smolgen_gen_sz=16)
    tied = TiedPassModelConfig(**asdict(cfg), loop_start=2, loop_length=4, loop_passes=2)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(126)
        for path, arch in ((base, cfg), (src, tied)):
            state = dict(build_model(arch).state_dict())
            if path == src:
                state["loop_gates"].fill_(0.125)
            torch.save({"model": state, "arch": checkpoint_arch(arch)}, path)
    return base, src, dest


def test_exact_export_and_recount(tmp_path: Path) -> None:
    base, src, dest = _fixture(tmp_path)
    args = (src, _sha(src), base, dest)
    with patch.object(op, "Q247_SHA256", _sha(base)):
        receipt = op.export(*args, create=True)
        assert json.loads(json.dumps(receipt, allow_nan=False)) == op.export(*args, create=False)
        assert receipt["sha256"] == _sha(dest)
        assert receipt["source_sha256"] == _sha(src)
        assert receipt["gate"] == 0.125
        assert receipt["source_blocks"] == [0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7]
        assert receipt["export_blocks"] == receipt["override_blocks"] == list(range(8))
        assert {"policy_own", "wdl"} <= set(receipt["heads"])
        out = torch.load(dest, weights_only=True)
        assert set(out) == {"model", "arch"}
        assert out["arch"] == torch.load(base, weights_only=True)["arch"]
        original = torch.load(src, weights_only=True)["model"]
        assert set(out["model"]) == set(original) - {"loop_gates"}
        assert all(torch.equal(v, original[k]) for k, v in out["model"].items())
        with pytest.raises(FileExistsError):
            op.export(*args, create=True)
        assert receipt["sha256"] == _sha(dest)
        out["model"]["embed.bias"][0] += 1
        torch.save(out, dest)
        with pytest.raises(ValueError, match="digest"):
            op.export(*args, create=False)


def test_refuse_wrong_lineage_or_structure(tmp_path: Path) -> None:
    base, src, dest = _fixture(tmp_path)
    with pytest.raises(ValueError, match="digest"):
        op.export(src, _sha(src), base, dest, create=True)
    with patch.object(op, "Q247_SHA256", _sha(base)):
        with pytest.raises(ValueError, match="digest"):
            op.export(src, _sha(base), base, dest, create=True)
        data = torch.load(src, weights_only=True)
        data["arch"]["loop_start"] = 1
        torch.save(data, src)
        with pytest.raises(ValueError, match="architecture"):
            op.export(src, _sha(src), base, dest, create=True)
        data["arch"]["loop_start"] = 2
        data["model"]["loop_gates"].fill_(float("nan"))
        torch.save(data, src)
        with pytest.raises(ValueError, match="tensor"):
            op.export(src, _sha(src), base, dest, create=True)
        assert not dest.exists()
