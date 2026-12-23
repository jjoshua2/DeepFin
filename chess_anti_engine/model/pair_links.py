"""Attention links between squares, read from the board: what the transformer trunk can use instead of smolgen.

ORIGIN. The ideas and formulas are those of lc0's network BT6 (LeelaChessZero/lc0 pull requests #2513, the net format,
and #2519, its backend) and of the PyTorch description of it in github.com/lepned/CeresTrain (MIT). lc0 is GPL-3. No
code was taken from either; this file is written from the formulas. Differences from BT6, for a net of 256 wide:

* the 34 board channels are found by counting the pieces between two squares, in one product, not square by square;
* a piece's query and key also weight the pair stream and the edge state, not only the board channels. In run BTS's net
  ``b6`` those terms were most of the links' size, and its attention became very sharp. ``weight_board_only`` is BT6's
  form; whether a net trained with it stays less sharp is not known;
* BT6's factor per head on the whole score is an option, ``head_scale``;
* the edge update has no triplet attention, and nothing multiplies the attention scores or weights ("door" and
  post-softmax gate in BT6), so the attention stays PyTorch's fused kernel with one additive bias.

THE LINKS. For head h, from-square i and to-square j, added to the attention score q_i.k_j / sqrt(d):

    bias[h, i, j] = sum_c (const[h, c] + q_i . query[h, :, c]) K[c, i, j] + sum_c (k_j . key[h, :, c]) K[c, j, i]

K stacks three groups of channels: the 34 board channels E (0 or 1), the pair stream Z and the edge state e.

* Z = rms(mix E + offset[file and rank difference]): fixed for a position, normalised over its own channels.
* e starts the same way. After a site block with scores H (before its softmax): e' = e + read(H), n = rms(e'),
  e = rms(e' + down(relu(up([n_ij, n_ji])))).
* policy_link: the from-to logits of policy_own get policy . Z.

const, query, key, policy, read and down start at zero (and scale at one), so a new net starts as the same net without links.

A CHEAPER FORM, not in BT6: with ``mixed_only`` K holds only Z, no edge state. A block's two products then have as many
channels as Z and not 34 more; they are thousands of small ones, which a GPU runs far below its speed for large ones.
``raw_by_constants`` adds sum_c raw[h, c] E[c, i, j], for all blocks in one product (raw starts at zero).

BT6'S WEIGHTING, ``weight_board_only``: query and key have tables for E alone, and Z counts by ``const``, for all blocks
in one product. ``head_scale`` multiplies a head's whole score, q_i.k_j / sqrt(d) + bias, by scale[h], which starts at 1.

THE BOARD CHANNELS (``BoardLinks``). Seventeen "i acts on j", each followed later by its transpose:

     0  1   our / their piece on i attacks j; sliders up to and including the first piece
     2  3   the same onto a piece of the same side (defends)
     4  5   our / their slider on i reaches j through exactly one piece (x-ray)
     6  7   a slider of ours / theirs attacks the piece on i, and the piece on j is the next one behind it (pin, skewer)
     8  9   our / their piece on i attacks a square next to the enemy king on j
    10 11   the same for the squares two away from it
    12      a piece on i stands next to a king on j (blocks an escape square)
    13 14   our / their attack i -> j that the last move opened
    15 16   the one that it closed

They come from input planes 0-11 (the pieces now) and 13-24 (one ply ago, seen by the same side) of the root-history
encodings; the legacy encoding stores other planes there and is refused (``model.ModelConfig``).

WHERE A PREVIOUS POSITION IS MISSING, channels 13-16 are zero: the input planes of one ply ago are then empty, and a
plain difference would call every attack new. That is so for a game's first position and for a bare FEN; every leaf
below such a root has its parent. Mirrored training rows need nothing: the planes of both plies are mirrored before the
net sees them, and the links of a mirrored board are the mirrored links. A tablebase only changes a row's targets or
ends its game; the planes, and so the links, stay those of the game.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from chess_anti_engine.utils.architecture import TrunkParts

BOARD_BASE_CHANNELS = 17
BOARD_CHANNELS = 2 * BOARD_BASE_CHANNELS
_PAWN, _KNIGHT, _BISHOP, _ROOK, _QUEEN, _KING = range(6)
_DIRECTIONS = ((1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1))  # the first four: diagonal
_NO_DIRECTION = len(_DIRECTIONS)
_OFFSETS = 15 * 15
_LINKS_PREFIX = "pair_links."


def is_link_table(name: str) -> bool:
    """A table of the links (a ``torch.compile`` prefix allowed): one number a channel, head or offset. It takes no
    weight decay.

    Decay pulls a table that is read sparsely towards zero while hardly any gradient holds it, and it is not the
    matrix of a layer: the rule "two or more dimensions decay" does not mean it. The three matrices of an edge site
    are such layers and decay like any other.
    """
    name = name.removeprefix("_orig_mod.")
    return name.startswith(_LINKS_PREFIX) and not name.startswith(_LINKS_PREFIX + "sites.")


def is_trunk_part_key(name: str) -> bool:
    """A state-dict key that only a net with trunk parts has."""
    name = name.removeprefix("_orig_mod.")
    return name.startswith((_LINKS_PREFIX, "final_norm.", "input_norm.")) or (
        name.startswith("blocks.") and any(part in name for part in (".gate_proj.", ".ffn.up.", ".ffn.down.")))


def _square_tables() -> dict[str, torch.Tensor]:
    """Fixed geometry. Square = row * 8 + column of the input planes; "we" move towards higher rows."""
    between = torch.zeros(64, 64, 64)                              # [i, j, s]: s lies strictly between i and j
    direction = torch.full((64, 64), _NO_DIRECTION, dtype=torch.long)  # of j seen from i, on a shared line
    offset = torch.zeros(64, 64, dtype=torch.long)
    pawn = torch.zeros(2, 64, 64, dtype=torch.bool)                # [ours, theirs]
    knight, near, two_away = (torch.zeros(64, 64, dtype=torch.bool) for _ in range(3))
    for i in range(64):
        for j in range(64):
            dr, dc = j // 8 - i // 8, j % 8 - i % 8
            far = max(abs(dr), abs(dc))
            offset[i, j] = 15 * (dr + 7) + dc + 7
            pawn[0, i, j], pawn[1, i, j] = (dr == 1 and abs(dc) == 1), (dr == -1 and abs(dc) == 1)
            knight[i, j] = {abs(dr), abs(dc)} == {1, 2}
            near[i, j], two_away[i, j] = far == 1, far == 2
            if far and (dr == 0 or dc == 0 or abs(dr) == abs(dc)):
                step = (dr // far, dc // far)
                direction[i, j] = _DIRECTIONS.index(step)
                for n in range(1, far):
                    between[i, j, i + n * (8 * step[0] + step[1])] = 1
    along = F.one_hot(direction, _NO_DIRECTION + 1)[..., :_NO_DIRECTION].float()
    return {
        "between": between.view(64 * 64, 64).T.contiguous(),       # [s, i * 64 + j]
        "direction": direction,
        "arrives": along.transpose(0, 1).contiguous(),             # [j, i, d]: a move from i to j has direction d
        "diagonal": direction < 4,
        "straight": (direction >= 4) & (direction < _NO_DIRECTION),
        "pawn": pawn, "knight": knight, "near": near,
        "rings": torch.stack((near, two_away), -1).float(),        # [king, square, ring]
        "offset": offset.view(-1),
    }


def _fixed(module: nn.Module, name: str, table: torch.Tensor) -> torch.Tensor:
    """A buffer that moves with the module and is in no checkpoint."""
    module.register_buffer(name, table, persistent=False)
    return table


class BoardLinks(nn.Module):
    """``[B, 34, 64, 64]`` bool from the input planes: entry ``[c, i, j]`` is "square i acts on square j"."""

    def __init__(self) -> None:
        super().__init__()
        tables = _square_tables()
        self.between = _fixed(self, "between", tables["between"])
        self.direction = _fixed(self, "direction", tables["direction"])
        self.arrives = _fixed(self, "arrives", tables["arrives"])
        self.diagonal = _fixed(self, "diagonal", tables["diagonal"])
        self.straight = _fixed(self, "straight", tables["straight"])
        self.pawn = _fixed(self, "pawn", tables["pawn"])
        self.knight = _fixed(self, "knight", tables["knight"])
        self.near = _fixed(self, "near", tables["near"])
        self.rings = _fixed(self, "rings", tables["rings"])

    @torch.no_grad()
    def forward(self, planes: torch.Tensor) -> torch.Tensor:  # skylos: ignore (nn.Module dispatch via __call__)
        with torch.autocast(device_type=planes.device.type, enabled=False):
            return self._links(planes)

    def _links(self, planes: torch.Tensor) -> torch.Tensor:
        b = planes.shape[0]
        # [B, ply (now, one ago), side (us, them), piece type, square]
        pieces = (torch.stack((planes[:, 0:12], planes[:, 13:25]), 1) > 0.5).view(b, 2, 2, 6, 64)
        side = pieces.any(3)
        occupied = side.any(2)                                                       # [B, ply, 64]
        # .float() twice: a cast of the model to bf16 casts the table too
        count = (occupied.float() @ self.between.float()).view(b, 2, 1, 64, 64)      # pieces between i and j
        clear = count < 0.5
        diagonal = (pieces[..., _BISHOP, :] | pieces[..., _QUEEN, :]).unsqueeze(-1)  # [B, ply, side, i, 1]
        straight = (pieces[..., _ROOK, :] | pieces[..., _QUEEN, :]).unsqueeze(-1)
        slides = (diagonal & clear & self.diagonal) | (straight & clear & self.straight)
        attacks = (slides | (pieces[..., _PAWN, :].unsqueeze(-1) & self.pawn)
                   | (pieces[..., _KNIGHT, :].unsqueeze(-1) & self.knight)
                   | (pieces[..., _KING, :].unsqueeze(-1) & self.near))
        now, ago = attacks.unbind(1)                                                 # [B, side, i, j]
        # An empty previous position is a missing one: nothing was gained or lost.
        ago = torch.where(occupied[:, 1].any(-1).view(b, 1, 1, 1), ago, now)

        kings = pieces[:, 0, :, _KING]                                               # [B, side, 64]
        one = (count[:, 0] > 0.5) & (count[:, 0] < 1.5)
        xray = (diagonal[:, 0] & one & self.diagonal) | (straight[:, 0] & one & self.straight)
        # through[b, side, t, d]: a slider of that side attacks square t while it moves in direction d
        hits = slides[:, 0].reshape(b * 2, 64, 64).permute(2, 0, 1).float()          # [t, B * 2, from]
        through = (torch.bmm(hits, self.arrives.float()) > 0.5).permute(1, 0, 2)     # [B * 2, t, d]
        onward = F.pad(through, (0, 1)).gather(2, self.direction.expand(b * 2, 64, 64)).view(b, 2, 64, 64)
        men = occupied[:, 0]
        pin = onward & clear[:, 0] & men[:, None, :, None] & men[:, None, None, :]
        # ring squares of the ENEMY king, then: does i attack any of them?
        rings = torch.einsum("bsk,kqr->bsqr", kings.flip(1).float(), self.rings.float())
        touches = (now.float() @ rings) > 0.5                                        # [B, side, i, ring]
        enemy_king = kings.flip(1).unsqueeze(2)
        blocks = men[:, None, :, None] & self.near & kings.any(1)[:, None, None, :]
        base = torch.cat((
            now, now & side[:, 0].unsqueeze(2), xray, pin,
            touches[..., 0:1] & enemy_king, touches[..., 1:2] & enemy_king,
            blocks, now & ~ago, ago & ~now,
        ), 1)
        return torch.cat((base, base.transpose(2, 3)), 1)


def _rms(x: torch.Tensor, dim: int) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.square().mean(dim, keepdim=True) + 1e-6)


@dataclass
class LinkState:
    """One forward's links. Never kept on the module: evaluators share one net between threads."""

    rows: torch.Tensor                 # [B * 64, channels, 64]: row i of every channel
    fixed: tuple[torch.Tensor, ...]    # the channels an edge update leaves alone, each [B, 64, channels, 64]
    pair: torch.Tensor | None          # Z, [B, pair_channels, 64, 64]
    edge: torch.Tensor | None          # e, [B, 64, 64, edge_channels]
    by_constants: torch.Tensor | None = None  # what channels add that no query or key weights, [B, blocks, heads, 64, 64]


class LayerLinks:
    """One block's view of the links: the block hands in its queries and keys and gets its bias. It keeps nothing, so that
    a checkpointed or compiled block has no side effect."""

    def __init__(self, links: PairLinks, layer: int, state: LinkState) -> None:
        self._links, self._layer, self._state = links, layer, state

    def scaled(self, q: torch.Tensor) -> torch.Tensor:
        """The queries times each head's factor. The attention and ``bias`` both take these."""
        scale = self._links.scale
        return q if scale is None else q * scale[self._layer].to(q.dtype).view(-1, 1, 1)

    def bias(self, q: torch.Tensor, k: torch.Tensor, other: torch.Tensor | None) -> torch.Tensor:
        """The block's whole additive bias ``[B, heads, 64, 64]``: the links plus ``other`` (smolgen, if any)."""
        out = self._links.bias(self._layer, q, k, self._state)
        if other is None:
            return out
        scale = self._links.scale  # it is a factor on the whole score, so on this part too
        return out + (other if scale is None else other * scale[self._layer].to(other.dtype).view(-1, 1, 1))

    def site_scores(self, q: torch.Tensor, k: torch.Tensor, bias: torch.Tensor) -> torch.Tensor | None:
        """The attention scores before the softmax, for the edge update after this block; ``None`` without a site."""
        if self._layer not in self._links.sites_after:
            return None
        return (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1]) + bias


class EdgeSite(nn.Module):
    """Updates the edge state from one block's attention scores."""

    def __init__(self, heads: int, channels: int, hidden: int) -> None:
        super().__init__()
        self.read = nn.Linear(heads, channels, bias=False)
        self.up = nn.Linear(2 * channels, hidden)
        self.down = nn.Linear(hidden, channels, bias=False)
        nn.init.zeros_(self.read.weight)
        nn.init.xavier_uniform_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        nn.init.zeros_(self.down.weight)

    def forward(self, edge: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:  # skylos: ignore
        dtype = edge.dtype
        edge = edge + self.read(scores.permute(0, 2, 3, 1))
        n = _rms(edge, -1).to(dtype)
        return _rms(edge + self.down(F.relu(self.up(torch.cat((n, n.transpose(1, 2)), -1)))), -1).to(dtype)


class PairLinks(nn.Module):
    """All learned tables of the links, for all blocks. ``ChessNet`` calls start, layer, finish_layer, policy_bias."""

    def __init__(self, parts: TrunkParts, *, layers: int, heads: int, head_dim: int) -> None:
        super().__init__()
        if parts.edge_sites and parts.edge_sites[-1] >= layers - 1:
            raise ValueError(f"trunk_parts.edge_sites {parts.edge_sites}: the last useful one of {layers} blocks is "
                             f"{layers - 2}; after the last block nothing reads the edge state")
        self.pair_channels, self.edge_channels = parts.pair_channels, parts.edge_channels
        self.blank_board, self.mixed_only = parts.blank_board, parts.mixed_only
        self.weight_board_only = parts.weight_board_only
        self.board = BoardLinks()
        self.offset_index = _fixed(self, "offset_index", _square_tables()["offset"])
        learned = parts.pair_channels + parts.edge_channels
        channels = learned if parts.mixed_only else BOARD_CHANNELS + learned
        self.const = nn.Parameter(torch.zeros(layers, heads, channels))
        self.scale = nn.Parameter(torch.ones(layers, heads)) if parts.head_scale else None
        self.weighted = BOARD_CHANNELS if parts.weight_board_only else channels      # the channels in a block's product
        self.query: nn.Parameter | None = None
        self.key: nn.Parameter | None = None
        if parts.link_query_key:
            self.query = nn.Parameter(torch.zeros(layers, heads, head_dim, self.weighted))
            self.key = nn.Parameter(torch.zeros(layers, heads, head_dim, self.weighted))
        self.mix: nn.Parameter | None = None
        self.offset: nn.Parameter | None = None
        if learned:
            self.mix = nn.Parameter(torch.randn(learned, BOARD_CHANNELS) * 0.5)
            self.offset = nn.Parameter(torch.randn(learned, _OFFSETS) * 0.5)
        self.policy = nn.Parameter(torch.zeros(parts.pair_channels)) if parts.policy_link else None
        self.raw = nn.Parameter(torch.zeros(layers, heads, BOARD_CHANNELS)) if parts.raw_by_constants else None
        self.sites_after = {layer: n for n, layer in enumerate(parts.edge_sites)}
        self.sites = nn.ModuleList(EdgeSite(heads, parts.edge_channels, parts.edge_hidden) for _ in parts.edge_sites)

    def start(self, planes: torch.Tensor, dtype: torch.dtype) -> LinkState:
        """The links of a batch of positions, in the dtype the attention runs in."""
        b = planes.shape[0]
        board = self.board(planes).to(dtype)
        if self.blank_board:
            board = torch.zeros_like(board)
        if self.mixed_only:
            return self._start_mixed(board)
        fixed = [board.transpose(1, 2)]
        pair = edge = by_constants = None
        if self.mix is not None and self.offset is not None:
            learned = self.mix @ board.view(b, BOARD_CHANNELS, 64 * 64) + self.offset[:, self.offset_index]
            if self.pair_channels:
                pair = _rms(learned[:, :self.pair_channels], 1).to(dtype).view(b, -1, 64, 64)
                if self.weight_board_only:
                    by_constants = self._by_constants(self.const[..., BOARD_CHANNELS:], pair)
                else:
                    fixed.append(pair.transpose(1, 2))
            if self.edge_channels:
                edge = _rms(learned[:, self.pair_channels:], 1).to(dtype).view(b, -1, 64, 64)
                edge = edge.permute(0, 2, 3, 1).contiguous()
        return LinkState(self._rows(fixed, edge), tuple(fixed), pair, edge, by_constants)

    def _by_constants(self, table: torch.Tensor, channels: torch.Tensor) -> torch.Tensor:
        """sum_c table[block, head, c] channels[c, i, j] for all blocks in one product."""
        if self.scale is not None:
            table = table * self.scale.unsqueeze(-1)
        out = table.to(channels.dtype).flatten(0, 1) @ channels.flatten(2)
        return out.view(-1, *table.shape[:2], 64, 64)

    def _of_block(self, table: torch.Tensor, layer: int, dtype: torch.dtype) -> torch.Tensor:
        """One block's part of ``const`` or ``key``, times its heads' factors. ``query`` meets them in the queries."""
        part = table[layer]
        if self.scale is not None:
            part = part * self.scale[layer].view(-1, *(1 for _ in part.shape[1:]))
        return part.to(dtype)

    def _start_mixed(self, board: torch.Tensor) -> LinkState:
        assert self.mix is not None
        assert self.offset is not None
        b, dtype = board.shape[0], board.dtype
        channels = board.view(b, BOARD_CHANNELS, 64 * 64)
        pair = _rms(self.mix @ channels + self.offset[:, self.offset_index], 1).to(dtype).view(b, -1, 64, 64)
        raw = None if self.raw is None else self._by_constants(self.raw, board)
        return LinkState(pair.transpose(1, 2).reshape(b * 64, -1, 64), (), pair, None, raw)

    @staticmethod
    def _rows(fixed: list[torch.Tensor] | tuple[torch.Tensor, ...], edge: torch.Tensor | None) -> torch.Tensor:
        parts = [*fixed] if edge is None else [*fixed, edge.transpose(2, 3)]
        return torch.cat(parts, 2).view(parts[0].shape[0] * 64, -1, 64)

    def layer(self, layer: int, state: LinkState) -> LayerLinks:
        return LayerLinks(self, layer, state)

    def bias(self, layer: int, q: torch.Tensor, k: torch.Tensor, state: LinkState) -> torch.Tensor:
        """The formula in the module's head, both sums in one product per block."""
        if self.mixed_only:
            return self._bias_mixed(layer, q, k, state)
        b, h, t, d = q.shape
        const = self._of_block(self.const[..., :self.weighted], layer, q.dtype)
        channels = const.shape[-1]
        if self.query is None or self.key is None:
            weights = const.expand(b * t, h, channels)
            return torch.bmm(weights, state.rows).view(b, t, h, t).transpose(1, 2)
        tables = torch.cat((self.query[layer].to(q.dtype), self._of_block(self.key, layer, q.dtype)))  # [2h, d, channels]
        vectors = torch.cat((q, k), 1).transpose(0, 1).reshape(2 * h, b * t, d)
        weights = torch.bmm(vectors, tables).transpose(0, 1) + F.pad(const, (0, 0, 0, h))  # [B * t, 2h, channels]
        by_query, by_key = torch.bmm(weights, state.rows).view(b, t, 2 * h, t).split(h, 2)
        out = by_query.transpose(1, 2) + by_key.permute(0, 2, 3, 1)
        return out if state.by_constants is None else out + state.by_constants[:, layer]

    def _bias_mixed(self, layer: int, q: torch.Tensor, k: torch.Tensor, state: LinkState) -> torch.Tensor:
        """The same formula over the pair stream alone, with one copy of q and k and the constants inside the product."""
        assert state.pair is not None
        b, h, t, d = q.shape
        const = self._of_block(self.const, layer, q.dtype)
        if self.query is None or self.key is None:
            out = (const @ state.pair.view(b, -1, t * t)).view(b, h, t, t)
        else:
            tables = torch.cat((self.query[layer].to(q.dtype), self._of_block(self.key, layer, q.dtype)))  # [2h, d, channels]
            vectors = torch.cat((q.transpose(0, 1), k.transpose(0, 1))).view(2 * h, b * t, d)
            weights = torch.baddbmm(F.pad(const, (0, 0, 0, h)).unsqueeze(1), vectors, tables)  # [2h, B * t, channels]
            by_query, by_key = torch.bmm(weights.transpose(0, 1), state.rows).view(b, t, 2 * h, t).split(h, 2)
            out = by_query.transpose(1, 2) + by_key.permute(0, 2, 3, 1)
        return out if state.by_constants is None else out + state.by_constants[:, layer]

    def finish_layer(self, layer: int, scores: torch.Tensor | None, state: LinkState) -> LinkState:
        """After a block: at a site, the updated edge state for the blocks that follow."""
        if scores is None:
            return state
        assert state.edge is not None
        edge = self.sites[self.sites_after[layer]](state.edge, scores)
        return LinkState(self._rows(state.fixed, edge), state.fixed, state.pair, edge)

    def policy_bias(self, state: LinkState) -> torch.Tensor | None:
        """What the pair stream adds to policy_own's from-to logits, ``[B, 64, 64]``."""
        if self.policy is None or state.pair is None:
            return None
        return torch.einsum("c,bcft->bft", self.policy.to(state.pair.dtype), state.pair)
