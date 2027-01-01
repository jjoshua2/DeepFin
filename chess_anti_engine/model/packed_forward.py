"""``FastForward`` for packed input rows: 166 64-bit words (1,328 bytes) a position in place of 175 planes of floats (44,800).

The words are the C encoder's (``encoding/_packed_row_impl.h`` names each of them); the planes are made from them inside the
forward, on the net's own device, and go into the unchanged forward of ``fast_forward.py``. Each number is the rounding to the
net's dtype of the number that the float encoder writes, so the net gets the same input, bit for bit (tests/test_packed_row.py).

The forward gives out the planes that it has made beside its answers (``UNPACKED``), and a player holds them against the live encoder
before its first game: those of the very programs that it plays with (simple_rl/packed_check.py). Nobody reads them during play. They should
cost no work: by its source (2.10) torch's compiler writes a concatenation of so many parts into a buffer, from which the net then reads, and that is what is
given out. That has not been looked at on a card.

The net says by ``takes_packed_rows`` what it wants to be fed: ``DirectGPUEvaluator`` reads it there, and the search reads it off
the evaluator. Nobody converts the one form into the other on the way: the wrong one is refused."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from chess_anti_engine.encoding.packed_row import check_packed_input
from chess_anti_engine.model.fast_forward import FastForward

#: The name under which the forward gives out the planes, [rows, PLANES, 64] in the net's dtype.
UNPACKED = "unpacked"
#: What the six planes of moves are divided by, and the kind of man each is for (0 = pawn .. 5 = king): features.py's order.
MOST_MOVES, MOVERS = (8.0, 13.0, 14.0, 27.0, 8.0, 4.0), (1, 2, 3, 4, 5, 0)


class Unpack(nn.Module):
    """Packed rows [rows, ROW_WORDS] -> the encoder's planes [rows, PLANES, 64], rounded to ``dtype``."""

    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.dtype = dtype
        # The tables are divided here, on the processor, as the encoder divides: a card divides by a number otherwise.
        with torch.device("cpu"):
            tables = {
                "square": torch.arange(64),
                "rule50": torch.arange(128).clamp(max=100).float() / 100.0,
                "storm": 1.0 - (7 - torch.arange(8)).float() / 7.0,
                "moves": torch.stack([torch.arange(32).float() / most for most in MOST_MOVES]),
            }
        for name, table in tables.items():
            self.register_buffer(name, table.to(dtype) if table.is_floating_point() else table, persistent=False)

    def _table(self, name: str) -> torch.Tensor:
        table = self._buffers[name]
        assert table is not None
        return table

    def forward(self, words: torch.Tensor) -> torch.Tensor:
        n, kind, square = words.shape[0], self.dtype, self._table("square")
        ones = (words[:, :165].unsqueeze(-1) >> square) & 1     # [rows, word, square]
        on, last = ones.to(kind), words[:, 165]

        def number(first: int, bits: int) -> torch.Tensor:
            """What ``bits`` words from ``first`` on say together of each square."""
            return sum((ones[:, first + b] << b for b in range(1, bits)), ones[:, first])

        def flags(first: int, count: int) -> torch.Tensor:
            return ((last.unsqueeze(1) >> (first + square[:count])) & 1).to(kind)

        def whole(values: torch.Tensor) -> torch.Tensor:
            """A plane with one value for each column of [rows, count]."""
            return values.unsqueeze(-1).expand(n, -1, 64)

        repeated = whole(flags(0, 8))
        out = [part for h in range(8) for part in (on[:, 12 * h:12 * h + 12], repeated[:, h:h + 1])]
        out += [whole(flags(8, 5)), whole(self._table("rule50")[(last >> 13) & 127].unsqueeze(1)),
                ((square & 7) == ((last >> 20) & 15).unsqueeze(1)).to(kind).unsqueeze(1), torch.ones_like(on[:, :1])]
        moves, table = number(160, 5), self._table("moves")
        attackers = torch.stack((number(148, 3), number(151, 3)), 1)
        storm = torch.stack((number(154, 3), number(157, 3)), 1)
        out += [on[:, 96:120],
                *((table[i][moves] * (ones[:, man] | ones[:, 6 + man]).to(kind)).unsqueeze(1) for i, man in enumerate(MOVERS)),
                on[:, 120:138], (attackers.to(kind) * 0.25).clamp(max=1.0), on[:, 138:146],
                ((attackers[:, :1] - attackers[:, 1:]).to(kind) * 0.25).clamp(-1.0, 1.0), on[:, 146:148],
                self._table("storm")[storm]]
        return torch.cat(out, 1)


class PackedForward(FastForward):
    """``FastForward`` fed with packed rows."""

    def __init__(self, model: Any, *, dtype: torch.dtype = torch.float16) -> None:
        super().__init__(model, dtype=dtype)
        check_packed_input(self.input_history_encoding, self.input_extra_features, where="this net's forward")
        self.takes_packed_rows = True
        self.unpack = Unpack(dtype).to(model.embed.weight.device)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.autocast(x.device.type, enabled=False):  # as FastForward: the evaluator's autocast has no part in the input either
            planes = self.unpack(x)
            return {**super().forward(planes), UNPACKED: planes}
