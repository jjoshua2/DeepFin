"""Two kinds of foreign chess net, and ours, behind one interface: positions in, scores of the legal moves and a value out.

* :class:`EarlyLc0Net` reads a weight file of Lc0's small self-play runs of 2018 and 2019 (112 classical planes, residual blocks
  with squeeze and excitation, a dense policy over Lc0's 1,858 moves, one value) and runs it in plain PyTorch.
  :class:`~chess_anti_engine.onnx.load.OnnxChessNet` serves Lc0's later nets, which have a win/draw/loss head; planes and move
  numbers come from the same functions here.
* :class:`SmallAttentionNet` runs the net that comes with arXiv 2609.37447 (10 x 192, 52 planes, 1,880 moves) from the numbers in
  its ONNX file.
* :class:`OwnNet` is one of our checkpoints.

The files are read as data. Every net returns raw scores (logits) padded with ``-inf`` and the expected result
``P(win) - P(loss)`` for the side to move, in [-1, 1]. A position must know its last eight boards and moves
(:data:`HISTORY`): each net then sees exactly the history that it was trained with, and nothing has to be made up.
"""
from __future__ import annotations

import gzip
import math
import struct
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import chess
import numpy as np
import torch
import torch.nn.functional as F

from chess_anti_engine.encoding import rep_fix
from chess_anti_engine.encoding._lc0_ext import CBoard, position_attackers, position_in_check
from chess_anti_engine.encoding.cboard_encode import cboard_from_board_fast, encode_cboard_batch
from chess_anti_engine.encoding.lc0 import LC0_FULL, lc0_gather_context_from_planes
from chess_anti_engine.moves import move_to_index
from chess_anti_engine.moves.encode import FULL_TO_COMPACT_POLICY, KNIGHT_DELTAS, QUEEN_DIRS
from chess_anti_engine.moves.leela_index import leela_gather_indices

HISTORY = 8  # plies that a position must have behind it
MOVES = 4672  # the search's move numbers: 73 planes for each square
PLANES = MOVES // 64


# ── Positions ──────────────────────────────────────────────────────────────


def _squares() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """From-square, to-square and underpromotion (0 none, 1 rook, 2 bishop, 3 knight) of the search's move numbers, as the
    side to move sees them. -1 where the move leaves the board."""
    out = np.full((3, MOVES), -1, np.int64)
    for i in range(MOVES):
        f, p = divmod(i, PLANES)
        x, y = f % 8, f // 8
        if p < 56:
            dx, dy = (d * (p % 7 + 1) for d in QUEEN_DIRS[p // 7])
        elif p < 64:
            dx, dy = KNIGHT_DELTAS[p - 56]
        else:
            dx, dy = (p - 64) % 3 - 1, 1
        if 0 <= x + dx < 8 and 0 <= y + dy < 8:
            out[:, i] = f, 8 * (y + dy) + x + dx, 0 if p < 64 else 3 - (p - 64) // 3
    return out[0], out[1], out[2]


FROM, TO, UNDER = _squares()


class Position:
    """A board with its history (the native board keeps the earlier boards) and the squares of its last eight moves."""

    __slots__ = ("board", "last")

    def __init__(self, board: CBoard, last: tuple[tuple[int, int], ...] = ()) -> None:
        self.board, self.last = board, last

    @classmethod
    def from_board(cls, board: chess.Board) -> Position:
        """``board`` with every move of its stack played again, so that repetitions and history are the game's."""
        replay = board.root()
        p = cls(cboard_from_board_fast(replay))
        for move in board.move_stack:
            p = p.push(move_to_index(move, replay))
            replay.push(move)
        return p

    def push(self, index: int) -> Position:
        flip = 0 if self.board.turn else 56
        board = self.board.copy()
        board.push_index(int(index))
        return Position(board, ((int(FROM[index]) ^ flip, int(TO[index]) ^ flip), *self.last[: HISTORY - 1]))

    def result(self) -> float | None:
        """None while the game goes on, else its value for the side to move: -1 mated, 0 drawn (threefold, fifty moves,
        too little material, stalemate)."""
        return float(self.board.terminal_value()) if self.board.is_game_over() else None


def _need_history(positions: Sequence[Position]) -> None:
    if rep_fix.current() is not True:
        raise ValueError("call encoding.rep_fix.apply(True) before the first board: these nets were trained with every repetition marked")
    if any(len(p.last) < HISTORY for p in positions):
        raise ValueError(f"a position with fewer than {HISTORY} moves behind it: these nets would need an invented history")


class Legal:
    """The legal moves of a batch, flat: ``row`` and ``column`` place each of the ``index`` entries in a padded table."""

    def __init__(self, legals: Sequence[np.ndarray]) -> None:
        counts = np.array([len(x) for x in legals])
        self.index = np.concatenate(legals).astype(np.int64)
        self.row = np.repeat(np.arange(len(legals)), counts)
        self.column = np.arange(len(self.index)) - np.repeat(np.cumsum(counts) - counts, counts)
        self.shape = (len(legals), int(counts.max()))

    def pad(self, flat: np.ndarray) -> np.ndarray:
        out = np.full(self.shape, -np.inf)
        out[self.row, self.column] = flat
        return out


class PlayNet:
    """``net(positions, legals)`` gives (scores of the legal moves, padded with -inf; expected result for the side to move)."""

    def __init__(self, name: str, device: str) -> None:
        self.name, self.device = name, device

    def __call__(self, positions: Sequence[Position], legals: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def _numpy(self, *tensors: torch.Tensor) -> list[np.ndarray]:
        return [t.float().cpu().numpy() for t in tensors]


def _to(device: str, x: Any) -> Any:
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, (tuple, list)):
        return type(x)(_to(device, y) for y in x)
    return {k: _to(device, y) for k, y in x.items()} if isinstance(x, dict) else x


# ── Lc0's small runs of 2018 and 2019 ──────────────────────────────────────


def _message(b: bytes) -> dict[int, list[Any]]:
    """The fields of one protocol buffer message: field number -> values, nested messages as bytes."""
    out: dict[int, list[Any]] = {}
    for number, value in _fields(b):
        out.setdefault(number, []).append(value)
    return out


def _fields(b: bytes) -> Iterator[tuple[int, Any]]:
    i = 0

    def varint() -> int:
        nonlocal i
        value = shift = 0
        while True:
            c = b[i]
            i += 1
            value |= (c & 127) << shift
            shift += 7
            if c < 128:
                return value

    while i < len(b):
        key = varint()
        kind = key & 7
        if kind == 0:
            yield key >> 3, varint()
            continue
        if kind not in (1, 2, 5):
            raise ValueError(f"wire type {kind} is not used by weight files")
        n = 8 if kind == 1 else 4 if kind == 5 else varint()
        if i + n > len(b):
            raise ValueError("the weight file ends inside a field")
        yield key >> 3, b[i : i + n]
        i += n


def _layer(b: bytes) -> torch.Tensor:
    """One tensor: 16-bit steps between a smallest and a largest number."""
    m = _message(b)
    lo, hi = (struct.unpack("<f", m[k][0])[0] if k in m else 0.0 for k in (1, 2))
    return torch.from_numpy((lo + (hi - lo) * np.frombuffer(m[3][0], "<u2").astype(np.float64) / 65535).astype(np.float32))


def _conv(b: bytes, channels: int, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Weight and bias of a convolution with its batch normalisation folded in (fields: 1 weights, 2 biases, 3 means,
    4 variances, 5 gammas, 6 betas)."""
    m = {k: _layer(v[0]) for k, v in _message(b).items()}
    w = m[1].reshape(-1, channels, size, size)
    bias = m.get(2, torch.zeros(len(w)))
    if 3 in m:
        gain = m.get(5, torch.ones(len(w))) / torch.sqrt(m[4] + 1e-5)
        w, bias = w * gain[:, None, None, None], (bias - m[3]) * gain + m.get(6, torch.zeros(len(w)))
    return w, bias


class EarlyLc0Net(PlayNet):
    """A weight file with one value (not win/draw/loss) and a dense policy; anything else is refused."""

    def __init__(self, path: str | Path, device: str = "cpu") -> None:
        super().__init__(Path(path).name, device)
        raw = Path(path).read_bytes()
        w = _message(_message(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)[10][0])
        if set(w) != {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}:
            raise ValueError(f"{self.name}: not a net with a dense policy and one value (fields {sorted(w)})")
        first = _conv(w[1][0], LC0_FULL.num_planes, 3)
        self.channels = c = len(first[0])
        blocks = []
        for b in w[2]:
            m = _message(b)
            if set(m) != {1, 2, 3}:
                raise ValueError(f"{self.name}: a block without squeeze and excitation")
            se = {k: _layer(v[0]) for k, v in _message(m[3][0]).items()}
            n = len(se[2])
            blocks.append((_conv(m[1][0], c, 3), _conv(m[2][0], c, 3), (se[1].reshape(n, c), se[2]), (se[3].reshape(2 * c, n), se[4])))
        policy, value = _conv(w[3][0], c, 1), _conv(w[6][0], c, 1)
        p_bias, v1_bias, v2_bias = (_layer(w[k][0]) for k in (5, 8, 10))
        if len(p_bias) != 1858 or len(v2_bias) != 1:
            raise ValueError(f"{self.name}: {len(p_bias)} moves and {len(v2_bias)} value outputs, expected 1858 and 1")
        self.weights = _to(device, {
            "first": first, "blocks": blocks, "policy": policy, "value": value,
            "p": (_layer(w[4][0]).reshape(1858, -1), p_bias),
            "v1": (_layer(w[7][0]).reshape(len(v1_bias), -1), v1_bias), "v2": (_layer(w[9][0]).reshape(1, -1), v2_bias)})

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(scores in Lc0's own order of moves, expected result) of a batch of 112 planes."""
        w = self.weights
        x = F.relu(F.conv2d(x, *w["first"], padding=1))
        for one, two, squeeze, excite in w["blocks"]:
            y = F.conv2d(F.relu(F.conv2d(x, *one, padding=1)), *two, padding=1)
            z = F.linear(F.relu(F.linear(y.mean((2, 3)), *squeeze)), *excite)[:, :, None, None]
            x = F.relu(x + y * torch.sigmoid(z[:, : self.channels]) + z[:, self.channels :])
        p = F.linear(F.relu(F.conv2d(x, *w["policy"])).flatten(1), *w["p"])
        v = F.linear(F.relu(F.linear(F.relu(F.conv2d(x, *w["value"])).flatten(1), *w["v1"])), *w["v2"])
        return p, torch.tanh(v[:, 0])

    @staticmethod
    def planes(positions: Sequence[Position]) -> np.ndarray:
        _need_history(positions)
        x = encode_cboard_batch([p.board for p in positions], input_history_encoding="lc0_root", input_extra_features="v1")
        return x[:, : LC0_FULL.num_planes]

    def __call__(self, positions: Sequence[Position], legals: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        x, legal = self.planes(positions), Legal(legals)
        p, v = self._numpy(*self.forward(torch.from_numpy(x).to(self.device)))
        slots = leela_gather_indices(*lc0_gather_context_from_planes(x, input_history_encoding="lc0_root"))
        return legal.pad(p[legal.row, slots[legal.row, FULL_TO_COMPACT_POLICY[legal.index]]]), v.astype(np.float64)


# ── The small attention net of arXiv 2609.37447 ────────────────────────────


def _their_moves() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Its numbers for our moves: as they stand, when a pawn becomes a queen, and when the king castles (king takes rook).
    It counts from-square by from-square: queen moves (north, then clockwise, near to far), knight moves, and on the seventh rank
    the promotions to each file (queen, rook, bishop, knight)."""
    rays = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
    jumps = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))
    numbers: dict[tuple[int, int, int], int] = {}
    for f in range(64):
        x, y = f % 8, f // 8
        steps = [(dx * d, dy * d, -1) for dx, dy in rays for d in range(1, 8)] + [(dx, dy, -1) for dx, dy in jumps]
        steps += [(dx, 1, q) for dx in (-1, 0, 1) for q in range(4)] if y == 6 else []
        for dx, dy, q in steps:
            if 0 <= x + dx < 8 and 0 <= y + dy < 8:
                numbers[f, 8 * (y + dy) + x + dx, q] = len(numbers)
    if len(numbers) != 1880:
        raise AssertionError(len(numbers))
    plain, queen, castle = (np.full(MOVES, -1, np.int64) for _ in range(3))
    for i in np.flatnonzero(FROM >= 0):
        f, t, under = int(FROM[i]), int(TO[i]), int(UNDER[i])
        plain[i] = numbers.get((f, t, under or -1), -1)
        if not under:
            queen[i] = numbers.get((f, t, 0), -1)
            if f == 4 and t in (2, 6):
                castle[i] = numbers[4, 7 if t == 6 else 0, -1]
    return plain, queen, castle


THEIR_PLAIN, THEIR_QUEEN, THEIR_CASTLE = _their_moves()
ALL, DARK = (1 << 64) - 1, 0xAA55AA55AA55AA55  # DARK: the dark squares, a1 first


class SmallAttentionNet(PlayNet):
    """The published net from the numbers of its ONNX file."""

    BLOCKS, WIDTH, HEADS, SMOLGEN = 10, 192, 6, 192

    def __init__(self, path: str | Path, device: str = "cpu") -> None:
        import onnx
        from onnx import numpy_helper

        super().__init__(Path(path).name, device)
        graph = onnx.load(str(path)).graph
        numbers = {t.name: numpy_helper.to_array(t).astype(np.float32) for t in graph.initializer
                   if numpy_helper.to_array(t).dtype.kind == "f"}
        makes = {n.output[0]: n for n in graph.node}
        constants = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in graph.node if n.op_type == "Constant"}

        def vec(name: str) -> torch.Tensor:
            return torch.from_numpy(numbers[name].copy())

        def mat(node: str) -> torch.Tensor:  # the exporter renames the weights of a matrix product, so ask the product
            return vec(next(x for x in makes[f"{node}/MatMul_output_0"].input if x in numbers))

        def dense(node: str, bias: str) -> tuple[torch.Tensor, torch.Tensor]:
            return mat(node), vec(f"{bias}.bias")

        def pair(name: str) -> tuple[torch.Tensor, torch.Tensor]:
            return vec(f"{name}.weight"), vec(f"{name}.bias")

        def constant(name: str) -> torch.Tensor:
            return torch.from_numpy(constants[f"/policy_head/{name}_output_0"].copy())

        blocks = []
        for i in range(self.BLOCKS):
            n, w = f"/backbone.{i}", f"backbone.{i}"
            blocks.append({
                "qkv": dense(f"{n}/query_key_value_projection", f"{w}.query_key_value_projection"),
                "squeeze": mat(f"{n}/attention_bias/compression"),
                **{k: pair(f"{w}.attention_bias.{v}") for k, v in
                   {"h": "hidden.0", "hn": "hidden.2", "g": "generator.0", "gn": "generator.2"}.items()},
                "out": dense(f"{n}/attention_output_projection", f"{w}.attention_output_projection"),
                "an": pair(f"{w}.attention_normalization"), "fn": pair(f"{w}.feedforward_normalization"),
                "f1": dense(f"{n}/feedforward/feedforward.0", f"{w}.feedforward.0"),
                "f2": dense(f"{n}/feedforward/feedforward.2", f"{w}.feedforward.2")})
        bank = next(x for x in numbers if numbers[x].shape == (self.SMOLGEN, 4096))
        self.scale = float(constants["/backbone.0/Constant_9_output_0"])
        self.weights = _to(device, {
            "start": dense("/start_block/projection", "start_block.projection"), "blocks": blocks, "bank": vec(bank),
            "gates": (vec("start_block.multiplicative_gate"), vec("start_block.additive_gate")), "eye": torch.eye(64)[None],
            **{k: dense(f"/policy_head/{v}_projection", f"policy_head.{v}_projection") for k, v in
               {"token": "token", "query": "query", "key": "key"}.items()},
            "promotion": mat("/policy_head/promotion_projection"),
            "gather": constant("Constant_6"), "p_gather": constant("Constant_16"), "p_scatter": constant("Constant_20").ravel(),
            "v0": (vec("value_head.0.weight").reshape(-1, self.WIDTH), vec("value_head.0.bias")),
            "v1": pair("value_head.3"), "v2": pair("value_head.5")})

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(scores in its own order of moves, win/draw/loss probabilities) of a batch of 52 planes."""
        w, n, width, heads = self.weights, len(x), self.WIDTH, self.HEADS

        def dense(t: torch.Tensor, m: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
            return t @ m[0] + m[1]

        t = F.mish(dense(torch.cat([x.flatten(2).transpose(1, 2), w["eye"].expand(n, 64, 64)], 2), w["start"]))
        t = t * w["gates"][0] + w["gates"][1]
        for b in w["blocks"]:
            q, k, v = dense(t, b["qkv"]).reshape(n, 64, 3, heads, -1).permute(2, 0, 3, 1, 4)
            s = F.layer_norm(F.silu(F.linear((t @ b["squeeze"]).flatten(1), *b["h"])), (self.SMOLGEN,), *b["hn"], eps=1e-3)
            s = F.layer_norm(F.silu(F.linear(s, *b["g"])), (heads * self.SMOLGEN,), *b["gn"], eps=1e-3)
            bias = (s.reshape(n, heads, self.SMOLGEN) @ w["bank"]).reshape(n, heads, 64, 64)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(n, 64, width)
            t = F.layer_norm(t + dense(a, b["out"]) * self.scale, (width,), *b["an"], eps=1e-6)
            h = dense(t, b["f1"])
            t = F.layer_norm(t + dense(h * F.relu(h), b["f2"]) * self.scale, (width,), *b["fn"], eps=1e-6)
        p = F.mish(dense(t, w["token"]))
        q, k = dense(p, w["query"]), dense(p, w["key"])
        moves = (q @ k.transpose(1, 2) / math.sqrt(width)).flatten(1)[:, w["gather"]]
        up = k[:, 56:] @ w["promotion"]
        moves = moves.index_add(1, w["p_scatter"], (up - up[:, :, 3:4]).reshape(n, 32)[:, w["p_gather"]])
        v = F.mish(t @ w["v0"][0].T + w["v0"][1]).transpose(1, 2).flatten(1)
        return moves, F.linear(F.mish(F.linear(v, *w["v1"])), *w["v2"]).softmax(1)

    @staticmethod
    def planes(positions: Sequence[Position]) -> np.ndarray:
        """Pieces of both sides, castling rights, occupied squares, checkers, en passant, repetitions, the last eight moves, a
        chequered plane, opposite bishops, then numbers: piece differences, the fifty-move clock, own pieces."""
        _need_history(positions)
        n = len(positions)
        bits, numbers = np.zeros((n, 40), np.uint64), np.zeros((n, 12), np.float32)
        black = np.zeros(n, bool)
        for i, p in enumerate(positions):
            b, white = p.board, bool(p.board.turn)
            own, other = (b.occ_white, b.occ_black) if white else (b.occ_black, b.occ_white)
            kinds, rights = (b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings), b.castling
            check = position_attackers(b, not white, (b.kings & own).bit_length() - 1) if position_in_check(b) else 0
            ep = b.ep_square
            bishops = b.bishops
            opposite = (bishops & own).bit_count() == (bishops & other).bit_count() == (bishops & DARK).bit_count() == 1
            bits[i] = [*(k & own for k in kinds), *(k & other for k in kinds),
                       *(ALL if rights & r else 0 for r in ((1, 2, 4, 8) if white else (4, 8, 1, 2))), own, other, check,
                       1 << ep if ep is not None and ep >= 0 and b.has_legal_en_passant() else 0,
                       ALL if b.is_repetition() else 0, ALL if b.is_threefold_repetition() else 0,
                       *(1 << s for move in p.last for s in move), 0, ALL if opposite and bishops.bit_count() == 2 else 0]
            black[i] = not white
            count = [(k & own).bit_count() for k in kinds]
            numbers[i] = [*(a - (k & other).bit_count() for a, k in zip(count, kinds, strict=True)), min(b.halfmove_clock, 100), *count[:5]]
        bits[black] = bits[black].byteswap()  # the board turned upside down
        bits[:, 38] = DARK
        out = np.empty((n, 52, 64), np.float32)
        out[:, :40] = np.unpackbits(bits.astype("<u8").view(np.uint8).reshape(n, 40, 8), axis=2, bitorder="little")
        out[:, 40:] = numbers[:, :, None]
        return out.reshape(n, 52, 8, 8)

    @staticmethod
    def slots(positions: Sequence[Position], legal: Legal) -> np.ndarray:
        """Its number for every legal move of the batch."""
        pawns, castler = np.zeros(len(positions), np.uint64), np.zeros(len(positions), bool)
        for i, p in enumerate(positions):
            b, white = p.board, bool(p.board.turn)
            own = b.occ_white if white else b.occ_black
            pawns[i] = b.pawns & own
            castler[i] = bool(b.kings & own & (1 << (4 if white else 60)))
            if not white:
                pawns[i] = pawns[i].byteswap()
        i, row = legal.index, legal.row
        pawn = pawns[row] >> FROM[i].astype(np.uint64) & np.uint64(1) == 1
        out = np.where(pawn & (TO[i] >= 56) & (UNDER[i] == 0), THEIR_QUEEN[i], THEIR_PLAIN[i])
        out = np.where(castler[row] & (THEIR_CASTLE[i] >= 0), THEIR_CASTLE[i], out)
        if (out < 0).any():
            raise ValueError("a legal move without a number in this net")
        return out

    def __call__(self, positions: Sequence[Position], legals: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        legal = Legal(legals)
        p, v = self._numpy(*self.forward(torch.from_numpy(self.planes(positions)).to(self.device)))
        return legal.pad(p[legal.row, self.slots(positions, legal)]), (v[:, 0] - v[:, 2]).astype(np.float64)


# ── Ours ───────────────────────────────────────────────────────────────────


class OwnNet(PlayNet):
    def __init__(self, path: str | Path, device: str = "cpu") -> None:
        from chess_anti_engine.uci.model_loader import enable_search_heads_only, load_model_from_checkpoint

        super().__init__(Path(path).name, device)
        self.model = load_model_from_checkpoint(str(path), device=device)
        enable_search_heads_only(self.model, volatility=False)
        if getattr(self.model, "history_rep_fix", None) is not True:
            # one flag for the whole process, and the foreign nets need it on
            raise ValueError(f"{self.name}: trained with another reading of repetitions than Lc0's nets")
        self.encoding = {k: getattr(self.model, k) for k in ("input_history_encoding", "input_extra_features")}

    @torch.inference_mode()
    def __call__(self, positions: Sequence[Position], legals: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        _need_history(positions)
        legal = Legal(legals)
        x = encode_cboard_batch([p.board for p in positions], **self.encoding)
        out = self.model(torch.from_numpy(x).to(self.device))
        p, v = self._numpy(out["policy_own"], out["wdl"].float().softmax(1))
        return legal.pad(p[legal.row, FULL_TO_COMPACT_POLICY[legal.index]]), (v[:, 0] - v[:, 2]).astype(np.float64)
