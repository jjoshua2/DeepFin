"""BT6-like trunk parts (model/pair_links.py): each is off by default, and each one that is on takes effect.

An earlier test of attack links in this project was empty: the option was on, no relation tensor ever reached the
net, and every loss was bit-identical to the run without it. So these tests ask of every option what changes in the
network's output or weights. ``test_trunk_parts_real_path.py`` asks the same through collect and replay.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, cast

import chess
import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from chess_anti_engine.encoding.encode import encode_position
from chess_anti_engine.inference import model_config_identity_key, reject_tied_aot
from chess_anti_engine.model import (
    ModelConfig,
    TrunkPartsModelConfig,
    build_model,
    check_loop_arch,
    checkpoint_arch,
    load_state_dict_tolerant,
    model_config_from_flat_config,
    model_config_from_manifest_dict,
    model_config_to_manifest_dict,
    resume_model_config_from_arch,
    trunk_parts_of,
    with_trunk_parts,
)
from chess_anti_engine.model.grow import GrowError, check_configs, check_structure, plan_growth
from chess_anti_engine.model.pair_links import BOARD_CHANNELS, BoardLinks, PairLinks
from chess_anti_engine.model.transformer import ChessNet, TransformerBlock
from chess_anti_engine.replay.augment import maybe_mirror_batch_arrays
from chess_anti_engine.simple_rl.learn import TrainSettings, build_trainer
from chess_anti_engine.uci.model_loader import load_model_from_checkpoint, model_config_from_arch
from chess_anti_engine.utils.architecture import TrunkParts

HISTORY = "lc0_root_legacy_meta"
LINKS: dict[str, Any] = {"pair_links": True, "pair_channels": 4, "link_query_key": True, "policy_link": True}
EDGES: dict[str, Any] = {"edge_channels": 4, "edge_sites": (0,), "edge_hidden": 8}
TRUNK: dict[str, Any] = {"output_gate": True, "gated_ffn": True, "pre_norm": True}
B7 = TrunkParts(**LINKS, **TRUNK)
E6 = TrunkParts(**LINKS, **EDGES, **TRUNK)
MIXED = replace(B7, mixed_only=True)
MIXED_RAW = replace(MIXED, raw_by_constants=True)
BT6 = replace(B7, weight_board_only=True, head_scale=True, input_norm=True)
E6_SCALED = replace(E6, head_scale=True)
MIXED_SCALED = replace(MIXED_RAW, head_scale=True)


def _base(**kw: Any) -> ModelConfig:
    """The scratch loop's net in small: same options, smaller numbers."""
    options: dict[str, Any] = {
        "num_layers": 3, "embed_dim": 32, "num_heads": 4, "ffn_mult": 1.5, "qkv_projection": "split",
        "use_deepnorm": True, "input_pos_encoding": "arc_adapter", "smolgen_mode": "per_layer",
        "smolgen_hidden_channels": 4, "smolgen_hidden_sz": 16, "smolgen_gen_sz": 16, "smolgen_relation_basis": True,
        "smolgen_bias_norm": "center_rms", "smolgen_bias_scale": "layer_head", "input_history_encoding": HISTORY,
        "policy_embedding_mode": "linear", "categorical_head_coupled": True, "aux_policy_head_dim": 16, **kw}
    return ModelConfig(**options)


def _parts_config(parts: TrunkParts = B7, **kw: Any) -> TrunkPartsModelConfig:
    base = _base(**{"use_smolgen": not parts.pair_links, "use_deepnorm": not parts.pre_norm,
                    "ffn_mult": 1.0 if parts.gated_ffn else 1.5, "qkv_projection": "fused", **kw})
    return cast(TrunkPartsModelConfig, with_trunk_parts(base, parts))


def _net(cfg: ModelConfig, seed: int = 3) -> ChessNet:
    torch.manual_seed(seed)
    return cast(ChessNet, build_model(cfg)).eval()


def _boards(count: int, seed: int = 5) -> list[chess.Board]:
    """Positions of random games with their real history: both sides to move, castling, promotions, en passant."""
    rng = np.random.default_rng(seed)
    out: list[chess.Board] = []
    while len(out) < count:
        board = chess.Board()
        for ply in range(int(rng.integers(1, 120))):
            moves = list(board.legal_moves)
            if not moves:
                break
            forcing = [m for m in moves if m.promotion or board.is_castling(m) or board.is_en_passant(m)]
            board.push(forcing[0] if forcing and ply % 2 else moves[int(rng.integers(len(moves)))])
        out.append(board)
    return out


def _encode(boards: list[chess.Board]) -> torch.Tensor:
    return torch.from_numpy(np.stack([
        encode_position(b, add_features=True, input_history_encoding=HISTORY, input_extra_features="v2_threats")
        for b in boards])).float()


@pytest.fixture(scope="module")
def planes() -> torch.Tensor:
    return _encode(_boards(6))


# ---------------------------------------------------------------------------------------------------------------
# The 34 board channels
# ---------------------------------------------------------------------------------------------------------------


def _attacks(board: chess.Board) -> np.ndarray:
    out = np.zeros((2, 64, 64), bool)
    for square, piece in board.piece_map().items():
        out[0 if piece.color else 1, square, list(board.attacks(square))] = True
    return out


def _want_links(board: chess.Board) -> np.ndarray:
    """The 17 base channels from python-chess alone, by taking pieces off the board, not by counting between."""
    ago = board.copy()
    if ago.move_stack:
        ago.pop()
    if board.turn == chess.BLACK:  # the net always sees its own side moving up the board
        board, ago = board.mirror(), ago.mirror()
    out = np.zeros((17, 64, 64), bool)
    now, before = _attacks(board), _attacks(ago)
    out[0], out[1] = now
    for square, piece in board.piece_map().items():
        side = 0 if piece.color else 1
        for hit in board.attacks(square):
            out[2 + side, square, hit] = board.color_at(hit) == piece.color
            if piece.piece_type in (chess.BISHOP, chess.ROOK, chess.QUEEN) and board.piece_at(hit):
                lifted = board.copy(stack=False)
                lifted.remove_piece_at(hit)
                for behind in set(lifted.attacks(square)) - set(board.attacks(square)):
                    out[4 + side, square, behind] = True
                    if board.piece_at(behind):
                        out[6 + side, hit, behind] = True
    for side, color in ((0, chess.BLACK), (1, chess.WHITE)):
        king = cast(int, board.king(color))
        for square in range(64):
            for hit in np.flatnonzero(now[side, square]):
                distance = chess.square_distance(int(hit), king)
                if distance in (1, 2):
                    out[8 + side + 2 * (distance - 1), square, king] = True
        for square in board.piece_map():
            out[12, square, king] |= chess.square_distance(square, king) == 1
    out[13], out[14], out[15], out[16] = (now[0] & ~before[0], now[1] & ~before[1],
                                          before[0] & ~now[0], before[1] & ~now[1])
    return out


def test_board_channels_equal_python_chess_through_the_real_encoder() -> None:
    boards = _boards(120)
    assert {b.turn for b in boards} == {True, False}
    got = BoardLinks()(_encode(boards)).numpy()
    want = np.stack([_want_links(b) for b in boards])
    for channel in range(17):
        assert want[:, channel].any(), f"channel {channel} never occurs: the sample does not test it"
        np.testing.assert_array_equal(got[:, channel], want[:, channel], err_msg=f"channel {channel}")
        np.testing.assert_array_equal(got[:, 17 + channel], want[:, channel].transpose(0, 2, 1))


def test_links_of_a_mirrored_row_are_the_mirrored_links() -> None:
    """Training mirrors a row's planes before the net sees them; both plies go through the same flip."""
    boards = _boards(12)
    x = _encode(boards)
    mirrored = maybe_mirror_batch_arrays(
        {"x": x.numpy(), "policy_target": np.zeros((len(x), 1858), np.float32)}, rng=np.random.default_rng(0),
        prob=1.0, input_history_encoding=HISTORY, rule="all")["x"]
    assert not np.array_equal(mirrored, x.numpy())
    flip = np.arange(64) ^ 7
    links = BoardLinks()
    want = links(x).numpy()[:, :, flip][:, :, :, flip]
    np.testing.assert_array_equal(links(torch.from_numpy(np.ascontiguousarray(mirrored))).numpy(), want)
    assert want[:, 13:17].any()


def test_without_a_previous_position_nothing_was_gained_or_lost() -> None:
    """A game's first position, or a bare FEN in the UCI engine, has empty planes one ply ago. Everything else about
    the position is unchanged, and the position after the next move has its real history again."""
    played = _boards(8)
    bare = [chess.Board(b.fen()) for b in played]
    x, y = _encode(played), _encode(bare)
    assert x[:, 13:25].any()
    assert not y[:, 13:25].any()
    links = BoardLinks()
    full, short = links(x), links(y)
    changes = [c for base in (13, 14, 15, 16) for c in (base, base + 17)]
    steady = [c for c in range(BOARD_CHANNELS) if c not in changes]
    assert full[:, changes].any()
    assert not short[:, changes].any()
    assert torch.equal(full[:, steady], short[:, steady])
    child = next(b for b in bare if not b.is_game_over()).copy()
    child.push(next(iter(child.legal_moves)))
    np.testing.assert_array_equal(links(_encode([child])).numpy()[0, :17], _want_links(child))


def test_board_channels_survive_a_model_cast_to_bf16(planes: torch.Tensor) -> None:
    assert torch.equal(BoardLinks().to(torch.bfloat16)(planes.to(torch.bfloat16)), BoardLinks()(planes))


# ---------------------------------------------------------------------------------------------------------------
# Off: the ordinary net
# ---------------------------------------------------------------------------------------------------------------


def _ordinary_forward(net: ChessNet, x: torch.Tensor) -> dict[str, torch.Tensor]:
    """The post-norm trunk of the scratch loop's net, written out here a second time."""
    b, h, layers = len(x), net.cfg.num_heads, net.cfg.num_layers
    t = torch.nn.functional.mish(net.embed(x.reshape(b, -1, 64).permute(0, 2, 1).contiguous()))
    t = t * torch.nn.functional.softplus(net._embed_gate_mul_raw) + net.embed_gate_add
    pos_adapter, smolgens, scale = net.pos_adapter, net.layer_smolgens, net.smolgen_layer_head_scale
    assert pos_adapter is not None
    assert smolgens is not None
    assert scale is not None
    t = t + pos_adapter(cast(torch.Tensor, net.arc_pos_encoding).expand(b, -1, -1))
    alpha = (2.0 * layers) ** -0.25
    for i, block in enumerate(net.blocks):
        blk = cast(TransformerBlock, block)
        bias = smolgens[i](t)
        var, mean = torch.var_mean(bias, dim=-1, correction=0, keepdim=True)
        bias = (bias - mean) * torch.rsqrt(var + 1e-6) * scale[i].view(1, -1, 1, 1)
        q, k, v = (cast(torch.nn.Module, p)(t).view(b, 64, h, -1).transpose(1, 2)
                   for p in (blk.q_proj, blk.k_proj, blk.v_proj))
        a = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        t = blk.ln1(t + blk.out_proj(a.transpose(1, 2).contiguous().view(b, 64, -1)) * alpha)
        t = blk.ln2(t + blk.ffn(t) * alpha)
    assert net.policy_embedding is not None
    return {"policy_own": net.policy_own(net.policy_embedding(t)), "wdl": net.value_wdl(t)}


def test_without_parts_the_net_is_the_ordinary_net_bit_for_bit(planes: torch.Tensor) -> None:
    net = _net(_base())
    assert net.pair_links is None
    assert net.final_norm is None
    assert all(cast(TransformerBlock, b).gate_proj is None and not cast(TransformerBlock, b).pre_norm for b in net.blocks)
    assert not [k for k in net.state_dict() if "pair_links" in k or "gate_proj" in k or "final_norm" in k]
    seen: list[tuple[int, dict[str, Any]]] = []
    for block in net.blocks:
        block.register_forward_pre_hook(lambda _m, args, kwargs: seen.append((len(args), kwargs)), with_kwargs=True)
    got, want = net(planes), _ordinary_forward(net, planes)
    assert seen[:3] == [(2, {})] * 3  # the blocks are called exactly as before the parts existed
    for name, value in want.items():
        assert torch.equal(got[name], value), name
    grads = []
    for out in (got, want):
        net.zero_grad()
        (out["policy_own"].clamp(-50, 50).square().mean() + out["wdl"].square().mean()).backward()
        grads.append({n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    for name, grad in grads[0].items():
        assert torch.equal(grad, grads[1][name]), name


def test_ordinary_checkpoints_and_manifests_do_not_mention_the_parts() -> None:
    cfg = _base()
    assert checkpoint_arch(cfg) == {"_schema_version": 20, **asdict(cfg)}
    assert "trunk_parts" not in asdict(cfg)
    assert "trunk_parts" not in model_config_to_manifest_dict(cfg)
    assert with_trunk_parts(cfg, None) is cfg


# ---------------------------------------------------------------------------------------------------------------
# On: starts as the same net without links, and then every table works
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("smolgen", [False, True])
@pytest.mark.parametrize("parts", [B7, E6, MIXED, MIXED_RAW, BT6], ids=["B7", "E6", "mixed", "mixed+raw", "BT6"])
def test_links_start_as_the_same_net_without_links(planes: torch.Tensor, smolgen: bool, parts: TrunkParts) -> None:
    kw = {"use_smolgen": smolgen, "use_deepnorm": False, "ffn_mult": 1.0, "qkv_projection": "fused"}
    plain = _net(with_trunk_parts(_base(**kw), TrunkParts(**TRUNK, input_norm=parts.input_norm)))
    linked = _net(with_trunk_parts(_base(**kw), parts))
    added = set(linked.state_dict()) - set(plain.state_dict())
    assert added
    assert all(k.startswith("pair_links.") for k in added)
    for key, tensor in plain.state_dict().items():
        assert torch.equal(tensor, linked.state_dict()[key]), key
    with torch.no_grad():
        for name, value in plain(planes).items():
            torch.testing.assert_close(linked(planes)[name], value, rtol=1e-5, atol=1e-5)


def test_the_output_gate_starts_at_one_and_leaves_the_other_weights_alone(planes: torch.Tensor) -> None:
    plain, gated = _net(_base()), _net(with_trunk_parts(_base(), TrunkParts(output_gate=True)))
    for key, tensor in plain.state_dict().items():
        assert torch.equal(tensor, gated.state_dict()[key]), key
    for name, value in plain(planes).items():
        assert torch.equal(gated(planes)[name], value), name


def _trained(cfg: ModelConfig, planes: torch.Tensor, steps: int = 3, **settings: Any) -> Any:
    torch.manual_seed(11)
    trainer = build_trainer(cfg, TrainSettings(device="cpu", optimizer="nadamw", lr=1e-2, **settings), log_dir=None)
    generator = torch.Generator().manual_seed(1)
    target = torch.randn((len(planes), 1858), generator=generator)
    for _ in range(steps):
        trainer.opt.zero_grad()
        out = trainer.model(planes)
        own = out["policy_own"]
        loss = torch.where(own > -1e8, own - target, torch.zeros_like(own)).square().mean() + out["wdl"].square().mean()
        loss.backward()
        trainer.opt.step()
    return trainer


def _blanked(net: ChessNet, planes: torch.Tensor) -> dict[str, torch.Tensor]:
    links = cast(PairLinks, net.pair_links)
    links.blank_board = True
    try:
        with torch.no_grad():
            return net(planes)
    finally:
        links.blank_board = False


@pytest.mark.parametrize("parts", [B7, E6, MIXED, MIXED_RAW, BT6], ids=["B7", "E6", "mixed", "mixed+raw", "BT6"])
def test_after_three_steps_every_table_is_off_zero_and_the_board_matters(parts: TrunkParts, planes: torch.Tensor) -> None:
    cfg = _parts_config(parts)
    fresh = _net(cfg)
    before = {k: v.clone() for k, v in fresh.state_dict().items()}
    with torch.no_grad():
        assert torch.equal(_blanked(fresh, planes)["policy_own"], fresh(planes)["policy_own"])  # zero tables: no effect
    trainer = _trained(cfg, planes)
    net = cast(ChessNet, trainer.model).eval()
    state = net.state_dict()
    assert {k for k in state if k.startswith("pair_links.")} == {
        n for n, _ in net.named_parameters() if n.startswith("pair_links.")}  # the fixed tables are in no checkpoint
    zero_at_start = ["pair_links.const", "pair_links.query", "pair_links.key", "pair_links.policy",
                     *(f"blocks.{i}.gate_proj.{w}" for i in range(3) for w in ("weight", "bias"))]
    if parts.edge_sites:
        zero_at_start += ["pair_links.sites.0.read.weight", "pair_links.sites.0.down.weight"]
    if parts.raw_by_constants:
        zero_at_start += ["pair_links.raw"]
    assert ("pair_links.scale" in state) == parts.head_scale
    if parts.head_scale:
        assert (before["pair_links.scale"] == 1).all()
        assert (state["pair_links.scale"] != 1).all()
    if parts.input_norm:
        assert not torch.equal(state["input_norm.weight"], before["input_norm.weight"])
    if parts.weight_board_only:
        assert state["pair_links.query"].shape[-1] == state["pair_links.key"].shape[-1] == BOARD_CHANNELS
    for key in zero_at_start:
        assert not before[key].any(), key
        assert state[key].any(), f"{key} is still zero after three steps"
    const = state["pair_links.const"]
    seen = BoardLinks()(planes).flatten(2).any(-1).any(0)
    assert ("pair_links.raw" in state) == parts.raw_by_constants
    if parts.mixed_only:
        assert const.shape[-1] == parts.pair_channels
    if raw := [state["pair_links.raw"]] if parts.raw_by_constants else [] if parts.mixed_only else [const[..., :BOARD_CHANNELS]]:
        assert (raw[0] != 0).any(0).any(0)[seen].all()  # each channel that occurs, not only some
        assert (raw[0] != 0).any(-1).all()              # in every block and head
    assert (const[..., -parts.pair_channels - parts.edge_channels:] != 0).any(0).any(0).all()
    # the tables that did not start at zero follow once something reads them
    fresh_twin = cast(ChessNet, _trained(cfg, planes, steps=0).model).state_dict()
    for key in ("pair_links.mix", "pair_links.offset", *(("pair_links.sites.0.up.weight",) if parts.edge_sites else ())):
        assert not torch.equal(state[key], fresh_twin[key]), key
    with torch.no_grad():
        out = net(planes)
    blank = _blanked(net, planes)
    # wdl sees the links only through the attention: a few 1e-4 after three steps in every form, where rounding is 1e-6.
    for name, least in (("policy_own", 1e-3), ("wdl", 1e-4)):
        assert (out[name] - blank[name]).abs().max() > least, name


def test_the_blank_control_arm_never_reads_the_board(planes: torch.Tensor) -> None:
    trainer = _trained(_parts_config(replace(B7, blank_board=True)), planes)
    links = cast(PairLinks, trainer.model.pair_links)
    assert not links.const[..., :BOARD_CHANNELS].any()
    assert links.const[..., BOARD_CHANNELS:].any()
    assert links.query is not None
    assert not links.query[..., :BOARD_CHANNELS].any()


def test_raw_by_constants_reads_the_board_beside_the_stream(planes: torch.Tensor) -> None:
    """The stream reads the board too, so blanking the board alone would not show that ``raw`` does."""
    net = _net(_parts_config(MIXED_RAW))
    links = cast(PairLinks, net.pair_links)
    assert links.raw is not None
    with torch.no_grad():
        before = net(planes)["wdl"]
        for layer in range(3):
            links.raw.zero_()[layer] = 3 * torch.randn(links.raw.shape[1:], generator=torch.Generator().manual_seed(layer))
            assert (net(planes)["wdl"] - before).abs().max() > 1e-4, layer
        links.blank_board = True
        assert torch.equal(net(planes)["wdl"], before)


@pytest.mark.parametrize("optimizer", ["nadamw", "adamw", "muon", "aurora"])
def test_the_table_of_constants_takes_no_weight_decay(optimizer: str) -> None:
    trainer = build_trainer(_parts_config(MIXED_RAW), TrainSettings(device="cpu", optimizer=optimizer), log_dir=None)
    decay = {id(p): float(g["weight_decay"]) for g in trainer.opt.param_groups for p in g["params"]}
    assert decay[id(dict(trainer.model.named_parameters())["pair_links.raw"])] == 0.0


@pytest.mark.parametrize("optimizer", ["nadamw", "adamw", "muon", "aurora"])
def test_the_factor_per_head_takes_no_weight_decay(optimizer: str) -> None:
    """It has two dimensions and starts at one: decay would cool every head without a reason."""
    trainer = build_trainer(_parts_config(BT6), TrainSettings(device="cpu", optimizer=optimizer), log_dir=None)
    decay = {id(p): float(g["weight_decay"]) for g in trainer.opt.param_groups for p in g["params"]}
    named = dict(trainer.model.named_parameters())
    assert named["pair_links.scale"].shape == (3, 4)
    assert decay[id(named["pair_links.scale"])] == 0.0


@pytest.mark.parametrize("optimizer", ["nadamw", "adamw", "muon", "aurora"])
def test_link_tables_take_no_weight_decay(optimizer: str) -> None:
    trainer = build_trainer(_parts_config(E6), TrainSettings(device="cpu", optimizer=optimizer), log_dir=None)
    decay = {id(p): float(g["weight_decay"]) for g in trainer.opt.param_groups for p in g["params"]}
    named = dict(trainer.model.named_parameters())
    tables = [n for n in named if n.startswith("pair_links.") and ".sites." not in n]
    assert sorted(tables) == [f"pair_links.{n}" for n in ("const", "key", "mix", "offset", "policy", "query")]
    assert all(decay[id(named[n])] == 0.0 for n in tables)
    assert all(decay[id(named[f"pair_links.sites.0.{n}.weight"])] > 0 for n in ("read", "up", "down"))
    assert decay[id(named["blocks.0.ffn.up.weight"])] > 0
    assert decay[id(named["blocks.0.gate_proj.weight"])] > 0
    assert set(decay) == {id(p) for p in named.values()}


# ---------------------------------------------------------------------------------------------------------------
# The formulas, written out a second time
# ---------------------------------------------------------------------------------------------------------------


def _rms(x: torch.Tensor, dim: int) -> torch.Tensor:
    return x / (x.square().mean(dim, keepdim=True) + 1e-6).sqrt()


def _randomise(net: ChessNet) -> None:
    generator = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if name.startswith("pair_links.") or ".gate_proj." in name:
                p.copy_(torch.randn(p.shape, generator=generator) * 0.2)


@pytest.mark.parametrize("own", [True, False], ids=["query-key", "head-only"])
@pytest.mark.parametrize("parts", [E6, MIXED, MIXED_RAW, BT6, E6_SCALED, MIXED_SCALED],
                         ids=["E6", "mixed", "mixed+raw", "BT6", "E6 scaled", "mixed+raw scaled"])
@pytest.mark.parametrize("smolgen", [False, True], ids=["", "smolgen too"])
def test_trunk_equals_the_written_out_formulas(planes: torch.Tensor, parts: TrunkParts, own: bool, smolgen: bool) -> None:
    if parts.weight_board_only and not own:
        pytest.skip("weight_board_only is about query and key")
    net = _net(_parts_config(replace(parts, link_query_key=own), use_smolgen=smolgen))
    _randomise(net)
    links = cast(PairLinks, net.pair_links)
    state = {k.removeprefix("pair_links."): v for k, v in net.state_dict().items() if k.startswith("pair_links.")}
    board = links.board(planes).float()
    row, col = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
    offset = 15 * (col // 8 - row // 8 + 7) + (col % 8 - row % 8 + 7)
    learned = torch.einsum("mc,bcij->bmij", state["mix"], board) + state["offset"][:, offset]
    pair, edge = _rms(learned[:, :4], 1), _rms(learned[:, 4:], 1) if parts.edge_channels else learned[:, 4:]
    inputs: list[tuple[Any, ...]] = []  # of each block: the tokens, smolgen's bias
    for block in net.blocks:
        block.register_forward_pre_hook(lambda _m, args: inputs.append(args))
    with torch.no_grad():
        out = net(planes)
        t = inputs[0][0]
        others = [args[1] for args in inputs]
        assert all((other is not None and bool(other.any())) == smolgen for other in others)
        ones = torch.ones(3, 4)
        for i, module in enumerate(net.blocks):
            blk = cast(TransformerBlock, module)
            y = blk.ln1(t)
            q, k, v = blk.qkv_proj(y).view(len(y), 64, 3, 4, 8).unbind(2)
            channels = pair if parts.mixed_only else torch.cat((board, pair, edge), 1)
            bias = torch.einsum("hc,bcij->bhij", state["const"][i], channels)
            if parts.raw_by_constants:
                bias = bias + torch.einsum("hc,bcij->bhij", state["raw"][i], board)
            if own:
                weighted = board if parts.weight_board_only else channels
                bias = bias + torch.einsum("bihd,hdc,bcij->bhij", q, state["query"][i], weighted)
                bias = bias + torch.einsum("bjhd,hdc,bcji->bhij", k, state["key"][i], weighted)
            scores = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(8) + bias
            if smolgen:
                scores = scores + others[i]
            scores = scores * state.get("scale", ones)[i].view(1, 4, 1, 1)
            a = torch.einsum("bhij,bjhd->bihd", scores.softmax(-1), v).reshape(len(y), 64, 32)
            assert blk.gate_proj is not None
            t = t + blk.out_proj(a * 2 * torch.sigmoid(blk.gate_proj(y)))
            gate, up = cast(Any, blk.ffn).up(blk.ln2(t)).split(32, -1)
            t = t + cast(Any, blk.ffn).down(torch.sigmoid(gate) * up)
            if i == 0 and parts.edge_channels:
                e = edge + torch.einsum("ch,bhij->bcij", state["sites.0.read.weight"], scores)
                n = _rms(e, 1)
                hidden = torch.einsum("mc,bcij->bmij", state["sites.0.up.weight"], torch.cat((n, n.transpose(2, 3)), 1))
                hidden = torch.relu(hidden + state["sites.0.up.bias"].view(1, -1, 1, 1))
                edge = _rms(e + torch.einsum("cm,bmij->bcij", state["sites.0.down.weight"], hidden), 1)
        assert net.final_norm is not None
        t = net.final_norm(t)
        assert net.policy_embedding is not None
        move = net.policy_own(net.policy_embedding(t), ft_bias=torch.einsum("c,bcij->bij", state["policy"], pair))
        torch.testing.assert_close(out["policy_own"], move, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(out["wdl"], net.value_wdl(t), rtol=1e-4, atol=1e-4)


def test_every_policy_path_adds_the_policy_link(planes: torch.Tensor) -> None:
    """The dense, the search-heads-only, the legal-count and the legal-row forward give the same move logits."""
    from chess_anti_engine.moves import COMPACT_TO_FULL_POLICY

    net = _net(_parts_config())
    _randomise(net)
    x = planes[:2]
    picks = torch.arange(0, 1858, 97)
    flat = torch.from_numpy(np.asarray(COMPACT_TO_FULL_POLICY))[picks].long()
    n = len(picks)
    with torch.no_grad():
        want = net(x)
        by_count = net(x, legal_flat=flat.repeat(2), legal_counts=torch.tensor([n, n]))
        by_row = net(x, legal_flat=flat.repeat(2), legal_rows=torch.arange(2).repeat_interleave(n))
        net._inference_only = True
        assert torch.equal(net(x)["policy_own"], want["policy_own"])
        net._inference_only = False
        for got in (by_count, by_row):
            torch.testing.assert_close(got["policy_own"].flatten()[:2 * n], want["policy_own"][:, picks].flatten())
        assert net.pair_links is not None
        assert net.pair_links.policy is not None
        net.pair_links.policy.zero_()
        without = net(x)
    assert not torch.equal(without["policy_own"], want["policy_own"])
    assert torch.equal(without["wdl"], want["wdl"])
    assert torch.equal(without["policy_soft"], want["policy_soft"])  # only the head that the search reads


# ---------------------------------------------------------------------------------------------------------------
# What the compiled, captured and training paths need
# ---------------------------------------------------------------------------------------------------------------


class _Recorder(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.ops: list[tuple[str, list[tuple[int, ...]]]] = []

    def __torch_dispatch__(self, func: Any, _types: Any, args: Any = (), kwargs: Any = None) -> Any:
        out = func(*args, **(kwargs or {}))
        outs = out if isinstance(out, (tuple, list)) else (out,)
        self.ops.append((str(func), [tuple(o.shape) for o in outs if isinstance(o, torch.Tensor)]))
        return out


@pytest.mark.parametrize("parts", [B7, E6, replace(B7, blank_board=True), MIXED_RAW, BT6],
                         ids=["B7", "E6", "blank", "mixed+raw", "BT6"])
def test_forward_can_be_captured_the_same_kernels_for_every_position(parts: TrunkParts) -> None:
    """A captured CUDA graph replays the kernels of its first batch. So the operations may not depend on the
    positions, no value may be read back to the CPU, and nothing may be allocated by content."""
    net = _net(_parts_config(parts))
    _randomise(net)
    net._inference_only = True
    streams = []
    for boards in (_boards(4), [chess.Board()] * 4, [chess.Board("8/8/8/8/8/8/k7/7K w - - 0 1")] * 4):
        with _Recorder() as record, torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            net(_encode(boards))
        streams.append(record.ops)
    assert streams[0] == streams[1] == streams[2]
    names = {name for name, _ in streams[0]}
    assert not {n for n in names if any(bad in n for bad in ("_local_scalar_dense", "nonzero", "masked_select", "unique",
                                                            "item"))}
    fused = [n for n, _ in streams[0] if "scaled_dot_product" in n]
    assert len(fused) == 3  # one fused attention a block: an open softmax would cost speed


@pytest.mark.parametrize("parts", [B7, E6, MIXED_RAW, BT6], ids=["B7", "E6", "mixed+raw", "BT6"])
def test_a_compiled_forward_has_no_graph_break_and_the_same_outputs(parts: TrunkParts, planes: torch.Tensor) -> None:
    net = _net(_parts_config(parts))
    _randomise(net)
    net._inference_only = True
    compiled = torch.compile(net, backend="aot_eager", fullgraph=True)
    with torch.no_grad():
        want, got = net(planes), compiled(planes)
    for name, value in want.items():
        assert torch.equal(got[name], value), name


def test_a_compiled_and_checkpointed_block_with_an_edge_site_has_no_side_effect(planes: torch.Tensor) -> None:
    grads = []
    for compiled in (False, True):
        net = _net(_parts_config(E6, use_gradient_checkpointing=True)).train()
        _randomise(net)
        run = torch.compile(net, backend="aot_eager", fullgraph=True) if compiled else net
        run(planes[:2])["wdl"].square().sum().backward()
        # a compiled graph gives a parameter that the loss does not reach a zero, not None
        grads.append({n: torch.zeros_like(p) if p.grad is None else p.grad for n, p in net.named_parameters()})
    assert grads[0]["pair_links.sites.0.read.weight"].any()
    for name, grad in grads[0].items():
        torch.testing.assert_close(grad, grads[1][name], msg=name)


def test_autocast_runs_the_links_in_the_attentions_dtype(planes: torch.Tensor, monkeypatch: pytest.MonkeyPatch) -> None:
    net = _net(_parts_config(E6))
    _randomise(net)
    seen: list[torch.dtype] = []
    links = cast(PairLinks, net.pair_links)
    start = links.start

    def noted(x: torch.Tensor, dtype: torch.dtype) -> Any:
        state = start(x, dtype)
        assert state.edge is not None
        seen.extend((state.rows.dtype, state.edge.dtype))
        return state

    monkeypatch.setattr(links, "start", noted)
    with torch.no_grad():
        exact = net(planes)["wdl"]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            rounded = net(planes.to(torch.bfloat16))["wdl"]
    assert seen == [torch.float32] * 2 + [torch.bfloat16] * 2
    torch.testing.assert_close(rounded.float(), exact, rtol=0.1, atol=0.05)


def test_gradient_checkpointing_gives_the_same_gradients(planes: torch.Tensor) -> None:
    grads = []
    for on in (False, True):
        net = _net(_parts_config(E6, use_gradient_checkpointing=on)).train()
        _randomise(net)
        net(planes)["wdl"].square().sum().backward()
        grads.append({n: p.grad for n, p in net.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    assert {"pair_links.sites.0.read.weight", "pair_links.query"} <= set(grads[0])
    for name, grad in grads[0].items():
        torch.testing.assert_close(grad, grads[1][name], msg=name)


# ---------------------------------------------------------------------------------------------------------------
# Specs, configs, checkpoints
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("bad", "match"), [
    ({}, "every part off"),
    ({"pair_channels": 4}, "without pair_links"),
    ({"output_gate": True, "blank_board": True}, "without pair_links"),
    ({"pair_links": True, "policy_link": True}, "needs pair_channels"),
    ({"pair_links": True, "blank_board": True}, "nothing to read"),
    ({"pair_links": True, "edge_channels": 4}, "go together"),
    ({"pair_links": True, "edge_channels": 4, "edge_sites": (1, 0), "edge_hidden": 4}, "rise"),
    ({"pair_links": True, "edge_channels": 4, "edge_sites": 1, "edge_hidden": 4}, "list of block numbers"),
    ({"pair_links": "true"}, "true or false"),
    ({"pair_links": 1}, "true or false"),
    ({"pair_links": True, "pair_channels": 4.0}, "integer"),
    ({"pair_links": True, "pair_channels": True}, "integer"),
    ({"output_gate": True, "mixed_only": True}, "without pair_links"),
    ({"pair_links": True, "mixed_only": True}, "needs pair_channels"),
    ({**LINKS, **EDGES, "mixed_only": True}, "no form with an edge state"),
    ({**LINKS, "raw_by_constants": True}, "belongs to mixed_only"),
    ({"output_gate": True, "head_scale": True}, "without pair_links"),
    ({"output_gate": True, "weight_board_only": True}, "without pair_links"),
    ({**LINKS, "link_query_key": False, "weight_board_only": True}, "needs link_query_key"),
    ({"pair_links": True, "link_query_key": True, "weight_board_only": True}, "needs link_query_key and pair_channels"),
    ({**LINKS, "mixed_only": True, "weight_board_only": True}, "no form with mixed_only"),
    ({**LINKS, **EDGES, "weight_board_only": True}, "or an edge state"),
    ({**LINKS, "input_norm": True}, "belongs to pre_norm"),
])
def test_options_that_would_do_nothing_or_are_mistyped_are_refused(bad: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        TrunkParts(**bad)


def test_a_net_that_cannot_use_its_parts_is_refused() -> None:
    with pytest.raises(ValueError, match="root-history"):
        with_trunk_parts(_base(input_history_encoding="legacy"), B7)
    with pytest.raises(ValueError, match="transformer"):
        with_trunk_parts(_base(kind="tiny"), B7)
    with pytest.raises(ValueError, match="DeepNorm"):
        build_model(_parts_config(B7, use_deepnorm=True))
    with pytest.raises(ValueError, match="one width"):
        build_model(_parts_config(B7, embed_dim_by_layer=(32, 32, 36)))
    with pytest.raises(ValueError, match="nothing reads the edge state"):
        build_model(_parts_config(replace(E6, edge_sites=(0, 2))))


def test_every_reader_and_writer_carries_the_parts(tmp_path: Path) -> None:
    from scripts.simple_rl_loop import random_init_arch

    cfg = _parts_config(E6)
    arch = checkpoint_arch(cfg)
    assert arch["_schema_version"] == 22
    assert model_config_from_arch(arch) == cfg
    assert resume_model_config_from_arch(arch, _base()) == cfg
    assert resume_model_config_from_arch(arch, cfg) == cfg
    manifest = json.loads(json.dumps(model_config_to_manifest_dict(cfg)))
    assert model_config_from_manifest_dict(manifest) == cfg
    flat = {**asdict(cfg), "model": "transformer"}
    assert model_config_from_flat_config(flat) == cfg
    path = tmp_path / "e6.json"
    path.write_text(json.dumps(model_config_to_manifest_dict(cfg) | {"use_gradient_checkpointing": False}))
    overrides = json.loads(path.read_text())
    del overrides["gradient_checkpointing"]
    path.write_text(json.dumps(overrides))
    raw, parsed = random_init_arch(model_config=str(path), arch_from=None)
    assert parsed == cfg
    assert raw["_schema_version"] == 22
    keys = {model_config_identity_key(c) for c in (cfg, _parts_config(B7), replace(cfg, trunk_parts=replace(E6, blank_board=True)))}
    assert len(keys) == 3
    assert model_config_identity_key(_net(cfg).cfg) != model_config_identity_key(_net(_parts_config(B7, num_layers=3)).cfg)


@pytest.mark.parametrize("parts", [BT6, E6_SCALED, MIXED_SCALED], ids=["BT6", "E6 scaled", "mixed+raw scaled"])
def test_the_factor_per_head_reaches_smolgen_too(parts: TrunkParts, planes: torch.Tensor) -> None:
    """At a factor of zero every score is zero, so nothing that makes scores can matter: no link, no query and no smolgen."""
    net = _net(_parts_config(parts, use_smolgen=True))
    _randomise(net)
    links = cast(PairLinks, net.pair_links)
    assert links.scale is not None

    def changed_by_other_smolgen_weights() -> float:
        with torch.no_grad():
            before = net(planes)["wdl"]
            smolgen = [p for n, p in net.named_parameters() if "smolgen" in n]
            assert smolgen
            for p in smolgen:
                p.add_(torch.randn(p.shape, generator=torch.Generator().manual_seed(4)))
            return float((net(planes)["wdl"] - before).abs().max())

    with torch.no_grad():
        links.scale.fill_(1.0)
    assert changed_by_other_smolgen_weights() > 1e-4
    with torch.no_grad():
        links.scale.zero_()
    assert changed_by_other_smolgen_weights() == 0.0


def test_the_input_norm_stands_between_the_input_stage_and_the_first_block(planes: torch.Tensor) -> None:
    net = _net(_parts_config(BT6))
    tokens: list[torch.Tensor] = []
    net.blocks[0].register_forward_pre_hook(lambda _m, args: tokens.append(args[0]))
    with torch.no_grad():
        net(planes)
    torch.testing.assert_close(tokens[0].mean(-1), torch.zeros(len(planes), 64), rtol=0, atol=1e-5)
    # The input stage starts small, so the norm's epsilon takes up to a hundredth of the variance.
    torch.testing.assert_close(tokens[0].var(-1, unbiased=False), torch.ones(len(planes), 64), rtol=0, atol=2e-2)


def test_the_bt6_form_goes_through_its_files(tmp_path: Path, planes: torch.Tensor) -> None:
    cfg = _parts_config(BT6)
    assert {k for k, v in checkpoint_arch(cfg)["trunk_parts"].items() if v is True} >= {"weight_board_only", "head_scale", "input_norm"}
    trainer = _trained(cfg, planes, steps=2)
    path = tmp_path / "bt6.pt"
    trainer.save(path)
    loaded = cast(ChessNet, load_model_from_checkpoint(path, device="cpu"))
    assert trunk_parts_of(loaded.cfg) == BT6
    with torch.no_grad():
        assert torch.equal(loaded.eval()(planes)["wdl"], cast(ChessNet, trainer.model).eval()(planes)["wdl"])
    for other in (replace(BT6, input_norm=False), replace(BT6, head_scale=False), replace(BT6, weight_board_only=False)):
        with pytest.raises(ValueError, match="trunk_parts mismatch"):
            load_state_dict_tolerant(_net(_parts_config(other)), trainer.model.state_dict())


def test_a_younger_option_is_named_only_when_it_is_on(tmp_path: Path, planes: torch.Tensor) -> None:
    """Nets from before the option: their files stay as they were, and are read as what they are."""
    first = {"pair_links", "pair_channels", "link_query_key", "policy_link", "blank_board", "edge_channels", "edge_sites",
             "edge_hidden", "output_gate", "gated_ffn", "pre_norm"}
    cfg, mixed = _parts_config(B7), _parts_config(MIXED_RAW)
    for payload in (checkpoint_arch(cfg), model_config_to_manifest_dict(cfg)):
        assert set(payload["trunk_parts"]) == first
    for payload in (checkpoint_arch(mixed), model_config_to_manifest_dict(mixed)):
        assert set(payload["trunk_parts"]) == first | {"mixed_only", "raw_by_constants"}
    assert model_config_from_arch(checkpoint_arch(mixed)) == mixed
    assert model_config_from_manifest_dict(json.loads(json.dumps(model_config_to_manifest_dict(mixed)))) == mixed
    with pytest.raises(ValueError, match="missing"):
        TrunkParts.from_payload({k: v for k, v in B7.payload().items() if k != "pre_norm"})
    trainer = _trained(mixed, planes, steps=1)
    path = tmp_path / "mixed.pt"
    trainer.save(path)
    loaded = cast(ChessNet, load_model_from_checkpoint(path, device="cpu"))
    assert trunk_parts_of(loaded.cfg) == MIXED_RAW
    with torch.no_grad():
        assert torch.equal(loaded.eval()(planes)["wdl"], cast(ChessNet, trainer.model).eval()(planes)["wdl"])
    # Without ``raw`` the tables of both forms have the same names, and a tolerant load would leave out those of another shape.
    plain_mixed = _net(_parts_config(MIXED))
    assert plain_mixed.state_dict().keys() == _net(cfg).state_dict().keys()
    with pytest.raises(ValueError, match="trunk_parts mismatch"):
        load_state_dict_tolerant(_net(cfg), plain_mixed.state_dict())


def test_the_run_yaml_reaches_the_built_net() -> None:
    from chess_anti_engine.tune.trainable import _build_trial_model_config
    from chess_anti_engine.tune.trainable_config_ops import _RESUME_CONSTRUCTION_BOUND_KEYS, _TOPOLOGY_KEYS
    from chess_anti_engine.tune.trial_config import TrialConfig
    from chess_anti_engine.utils.config_yaml import flatten_run_config_defaults

    cfg = _parts_config(B7)
    model = {k: v for k, v in model_config_to_manifest_dict(cfg).items() if k != "history_rep_fix"}
    flat = flatten_run_config_defaults({"model": model})
    built = _build_trial_model_config(TrialConfig.from_dict(flat))
    assert trunk_parts_of(built) == B7
    net = cast(ChessNet, build_model(built))
    assert net.pair_links is not None
    assert net.final_norm is not None
    assert {"trunk_parts"} <= _TOPOLOGY_KEYS & _RESUME_CONSTRUCTION_BOUND_KEYS
    for off in ({}, {"trunk_parts": None}):
        ordinary = {k: v for k, v in model.items() if k != "trunk_parts"} | off
        tc = TrialConfig.from_dict(flatten_run_config_defaults({"model": ordinary}))
        assert type(_build_trial_model_config(tc)) is ModelConfig
    del model["trunk_parts"]["pre_norm"]
    with pytest.raises(ValueError, match="must name every option"):
        TrialConfig.from_dict(flatten_run_config_defaults({"model": model}))


def test_a_checkpoint_of_other_parts_is_refused(tmp_path: Path, planes: torch.Tensor) -> None:
    cfg = _parts_config(B7)
    arch, ordinary = checkpoint_arch(cfg), checkpoint_arch(_base())
    for bad in ({**arch, "_schema_version": 20}, {**arch, "_schema_version": 23}, {**ordinary, "_schema_version": 22},
                {**arch, "trunk_parts": {"pair_links": True}}, {**arch, "loop_start": 0},
                {k: v for k, v in arch.items() if k != "trunk_parts"}):
        with pytest.raises(ValueError, match=r"schema|trunk_parts"):
            model_config_from_arch(bad)
        with pytest.raises(ValueError, match=r"schema|trunk_parts"):
            resume_model_config_from_arch(bad, _base())
    with pytest.raises(ValueError, match="asks for"):  # a run config that asks for parts the checkpoint lacks
        resume_model_config_from_arch(ordinary, cfg)
    blank = replace(cfg, trunk_parts=replace(B7, blank_board=True))
    for other in (blank, _base()):
        with pytest.raises(ValueError, match="trunk_parts mismatch"):
            check_loop_arch(arch, other)
    check_loop_arch(json.loads(json.dumps(arch)), _net(cfg))
    with pytest.raises(ValueError, match="trunk_parts mismatch"):
        load_state_dict_tolerant(_net(_base()), _net(cfg).state_dict())
    with pytest.raises(ValueError, match="trunk_parts mismatch"):
        load_state_dict_tolerant(_net(cfg), _net(_parts_config(E6)).state_dict())

    trainer = _trained(cfg, planes)
    trainer.save(tmp_path / "trainer.pt")
    loaded = load_model_from_checkpoint(tmp_path / "trainer.pt")
    trainer.model.eval()
    with torch.no_grad():
        assert torch.equal(loaded(planes)["policy_own"], trainer.model(planes)["policy_own"])


def test_aot_packages_and_growth_refuse_the_parts() -> None:
    cfg = _parts_config(B7)
    net = _net(cfg)
    for kw in ({"config": cfg}, {"arch": checkpoint_arch(cfg)}, {"keys": net.state_dict()}):
        with pytest.raises(ValueError, match="AOT packages do not support trunk_parts"):
            reject_tied_aot(**cast(Any, kw))
    reject_tied_aot(_net(_base()).state_dict(), config=_base(), arch=checkpoint_arch(_base()))
    with pytest.raises(GrowError, match="trunk_parts"):
        check_structure(net)
    with pytest.raises(GrowError, match="trunk_parts"):
        check_configs(cfg, replace(cfg, num_layers=4), plan_growth(3, [1]))
