from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import chess
import pytest
import torch
from torch import nn

from chess_anti_engine.encoding.model_inputs import encode_positions_batch_for_model
from chess_anti_engine.model import ARCH_SCHEMA_VERSION, ModelConfig, build_model
from chess_anti_engine.model.transformer import ChessNet
from chess_anti_engine.moves import FULL_TO_COMPACT_POLICY, move_to_index
from chess_anti_engine.uci.model_loader import load_model_from_checkpoint, model_config_from_arch
from tests.simple_rl_helpers import S256X8, S256X8_PARAMS


def test_s256x8_checkpoint_and_eager_forwards(tmp_path: Path) -> None:
    arch = {"_schema_version": ARCH_SCHEMA_VERSION, **S256X8}
    torch.manual_seed(1924)
    baseline = build_model(model_config_from_arch(arch)).eval()
    path = tmp_path / "model.pt"
    torch.save({"arch": arch, "model": baseline.state_dict()}, path)
    loaded = cast(ChessNet, load_model_from_checkpoint(path, require_complete=True))
    assert tuple(loaded.state_dict()) == tuple(baseline.state_dict())
    parameters = tuple(loaded.parameters())
    assert sum(p.numel() for p in parameters) == S256X8_PARAMS

    boards = [chess.Board(), chess.Board()]
    boards[1].push_uci("e2e4")
    moves = [[move_to_index(move, board) for move in board.legal_moves] for board in boards]
    x = torch.from_numpy(encode_positions_batch_for_model(loaded, boards)).float()
    legal_flat = torch.tensor([move for row in moves for move in row], dtype=torch.long)
    legal_counts = torch.tensor([len(row) for row in moves], dtype=torch.long)
    legal_rows = torch.repeat_interleave(torch.arange(len(boards)), legal_counts)
    compact = torch.as_tensor(FULL_TO_COMPACT_POLICY, dtype=torch.long)[legal_flat]
    assert bool((compact >= 0).all())

    assert loaded.layer_smolgens is not None
    layers: dict[nn.Module, tuple[str, int]] = {}
    for idx, (block, smolgen) in enumerate(zip(loaded.blocks, loaded.layer_smolgens, strict=True)):
        layers[smolgen] = ("smolgen", idx)
        layers[block] = ("block", idx)
    trace: list[tuple[str, int, torch.Tensor]] = []

    def record(module: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        trace.append((*layers[module], args[0]))

    with torch.inference_mode():
        one_pass = baseline(x)
        torch.testing.assert_close(loaded(x), one_pass, rtol=0, atol=0)
        hooks = [layer.register_forward_pre_hook(record) for layer in layers]
        try:
            two_pass = loaded(x, middle_block_passes=2)
        finally:
            for hook in hooks:
                hook.remove()
        torch.testing.assert_close(loaded(x, middle_block_passes=1), one_pass, rtol=0, atol=0)
        assert two_pass.keys() == one_pass.keys()
        for name, output in two_pass.items():
            assert output.shape == one_pass[name].shape
            assert bool(output.isfinite().all())
        assert not torch.equal(two_pass["policy_own"], one_pass["policy_own"])
        assert not torch.equal(two_pass["wdl"], one_pass["wdl"])
        for legal in (
            loaded.forward_legal_policy(x, legal_flat, legal_counts, middle_block_passes=2),
            loaded.forward_legal_policy_rows(x, legal_flat, legal_rows, middle_block_passes=2),
            loaded(x, legal_flat=legal_flat, legal_counts=legal_counts, middle_block_passes=2),
            loaded(x, legal_flat=legal_flat, legal_rows=legal_rows, middle_block_passes=2),
        ):
            torch.testing.assert_close(legal["policy_own"], two_pass["policy_own"][legal_rows, compact])
            torch.testing.assert_close(legal["wdl"], two_pass["wdl"], rtol=0, atol=0)

    order = (0, 1, 2, 3, 4, 3, 4, 5, 6, 7)
    assert [(kind, idx) for kind, idx, _ in trace] == [
        (kind, idx) for idx in order for kind in ("smolgen", "block")
    ]
    for bias_call, block_call in zip(trace[::2], trace[1::2], strict=True):
        assert bias_call[2] is block_call[2]
    for idx in (3, 4):
        first, second = [t for kind, layer_idx, t in trace if kind == "smolgen" and layer_idx == idx]
        assert not torch.equal(first, second)
        assert loaded.blocks[idx].residual_branch_scale == (2 * 8) ** -0.25
    assert all(old is new for old, new in zip(parameters, loaded.parameters(), strict=True))


def _small_config() -> ModelConfig:
    return ModelConfig(
        embed_dim=16, num_layers=8, num_heads=2, use_deepnorm=True, smolgen_mode="per_layer",
        smolgen_hidden_channels=4, smolgen_hidden_sz=16, smolgen_gen_sz=16,
    )


def test_two_pass_gradient_checkpointing() -> None:
    torch.manual_seed(1924)
    cfg = _small_config()
    eager = cast(ChessNet, build_model(cfg))
    checkpointed = build_model(replace(cfg, use_gradient_checkpointing=True))
    checkpointed.load_state_dict(eager.state_dict(), strict=True)
    inputs = torch.randn(2, eager.cfg.in_planes, 8, 8)

    def run(model: nn.Module) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        x = inputs.detach().requires_grad_()
        outputs = model(x, middle_block_passes=2)
        loss = outputs["policy_own"].square().mean() + outputs["wdl"].square().mean()
        loss.backward()
        assert x.grad is not None
        grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
        return outputs, {**grads, "input": x.grad}

    outputs, grads = run(eager)
    checked_outputs, checked_grads = run(checkpointed)
    torch.testing.assert_close(checked_outputs, outputs, rtol=0, atol=0)
    torch.testing.assert_close(checked_grads, grads, rtol=0, atol=0)
    assert all(bool(grad.isfinite().all()) for grad in grads.values())
    for name in ("input", "blocks.3.out_proj.weight", "blocks.4.out_proj.weight",
                 "layer_smolgens.3.dense1.weight", "layer_smolgens.4.dense1.weight"):
        assert bool(grads[name].count_nonzero()), name


@pytest.mark.parametrize("passes", [0, 3, True, 2.0])
def test_invalid_passes_are_rejected(passes: Any) -> None:
    model = cast(ChessNet, build_model(_small_config()))
    with pytest.raises(ValueError, match="must be the integer 1 or 2"):
        model(torch.zeros(1, model.cfg.in_planes, 8, 8), middle_block_passes=passes)


@pytest.mark.parametrize("overrides", [
    {"num_layers": 7}, {"use_smolgen": False}, {"smolgen_mode": "shared"},
    {"embed_dim_by_layer": (16, 16, 16, 16, 24, 24, 16, 16)},
])
def test_two_pass_requires_the_pilot_topology(overrides: dict[str, Any]) -> None:
    model = cast(ChessNet, build_model(replace(_small_config(), **overrides))).eval()
    x = torch.zeros(1, model.cfg.in_planes, 8, 8)
    with torch.inference_mode():
        assert model(x)["wdl"].shape == (1, 3)
    with pytest.raises(ValueError, match="eight uniform-width blocks with per-layer Smolgen"):
        model(x, middle_block_passes=2)


def test_two_pass_rejected_for_engine_inference_only_model() -> None:
    model = cast(ChessNet, build_model(_small_config()))
    model._inference_only = True
    x = torch.zeros(1, model.cfg.in_planes, 8, 8)
    with pytest.raises(RuntimeError, match="direct eager model call"):
        model(x, middle_block_passes=2)
    with pytest.raises(RuntimeError, match="direct eager model call"):
        model.forward_legal_policy_rows(x, torch.tensor([877]), torch.tensor([0]), middle_block_passes=2)


def test_two_pass_refuses_capture_after_compiled_one_pass() -> None:
    model = cast(ChessNet, build_model(_small_config())).eval()
    x = torch.zeros(1, model.cfg.in_planes, 8, 8)
    graphs: list[torch.fx.GraphModule] = []

    def backend(graph: torch.fx.GraphModule, _inputs: list[torch.Tensor]) -> Any:
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(model, backend=backend)
    with torch.inference_mode():
        torch.testing.assert_close(compiled(x), model(x), rtol=0, atol=0)
        assert graphs
        count = len(graphs)
        with pytest.raises(AssertionError, match="direct eager model call"):
            compiled(x, middle_block_passes=2)
        assert len(graphs) == count
