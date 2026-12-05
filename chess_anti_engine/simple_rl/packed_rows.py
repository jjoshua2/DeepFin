"""Bit-packed in-RAM storage for a training window's ``x`` and ``legal_mask``.

The exact-once trainer holds every train row of its window in host RAM
(``learn.load_window``). At 175 float16 planes, ``x`` is 22,400 bytes of a
row's ~28,000, which caps a window at about 2.4M rows on this host. Most
planes are exactly 0 or 1 by construction, so they are stored here as bits and
rebuilt per batch, on the host, before the batch leaves the sampler.

Nothing is inferred from data. The set of NON-binary planes is a declared
constant of the input encoding (``NONBINARY_PLANES``, keyed by the shard's
``_input_history_encoding`` and plane count); every other plane must hold
exactly the float16 bit patterns of 0.0 (0x0000) or 1.0 (0x3C00) on EVERY row
packed. A row that does not -- including a -0.0, which compares equal to 0 but
would not round-trip -- is REFUSED with its shard and row, never coerced. The
non-binary planes are kept as float16, bit for bit. ``legal_mask`` must hold
exactly 0 or 1 (uint8) and is packed the same way.

``take_rows`` rebuilds exactly the array ``np.asarray(dense)[idx]`` would give
(dtype, shape, C-contiguous layout and bytes); ``tests/test_simple_rl_packed_rows.py``
proves that against the unpacked loader on real shards.
"""
from __future__ import annotations

from typing import Any

import numpy as np

# The planes of a stored ``x`` that are NOT exactly 0/1, by encoding (plane count).
# lc0_root_legacy_meta + v2_threats (175 planes), from the encoders' definitions:
#   109        rule50: min(halfmove_clock, 100) / 100   (lc0.apply_lc0_root_legacy_meta_planes)
#   136..141   mobility, per piece type, normalized move counts (features.py extra [24:30])
#   160, 161   attacker counts / 4, clamped to 1        (features.py extra [48], [49])
#   170        control: (our - their attackers) / 4, clamped to [-1, 1]   (extra [58])
#   173, 174   pawn storm, scaled by rank closeness     (extra [61], [62])
# Every other plane (history piece planes, repetition markers, castling, the EP-file
# marker in the legacy-meta movecount slot, colour, ones, and the binary feature maps)
# is written as 0.0 / 1.0 only.
NONBINARY_PLANES: dict[tuple[str, int], tuple[int, ...]] = {
    ("lc0_root_legacy_meta", 175): (109, 136, 137, 138, 139, 140, 141, 160, 161, 170, 173, 174),
}
_F16_ZERO = np.uint16(0x0000)
_F16_ONE = np.uint16(0x3C00)


class PackedRowsRefused(ValueError):
    """A row cannot be packed exactly (or the encoding has no declared plane set)."""


def _name(src_rows: np.ndarray | None, r: Any) -> int:
    return int(r) if src_rows is None else int(np.asarray(src_rows)[int(r)])


def _rows_index(idx: Any) -> np.ndarray:
    idx = np.asarray(idx)
    if idx.ndim != 1:
        raise IndexError(f"packed rows are taken by a 1-D row index, got shape {idx.shape}")
    return idx


def nonbinary_planes(encoding: str, planes: int) -> tuple[int, ...]:
    key = (str(encoding), int(planes))
    if key not in NONBINARY_PLANES:
        raise PackedRowsRefused(f"no declared non-binary plane set for input encoding {key}; packing refused "
                                f"(declared: {sorted(NONBINARY_PLANES)})")
    return NONBINARY_PLANES[key]


class PackedPlanes:
    """``x`` rows (n, C, 8, 8) float16: binary planes as bits, the rest float16."""

    def __init__(self, n: int, planes: int, encoding: str) -> None:
        self.dense_idx = np.asarray(nonbinary_planes(encoding, planes), dtype=np.int64)
        self.binary_idx = np.setdiff1d(np.arange(planes), self.dense_idx)
        self.planes = int(planes)
        self.encoding = str(encoding)
        self.shape = (int(n), self.planes, 8, 8)
        self.dtype = np.dtype(np.float16)
        self.nbits = int(self.binary_idx.size) * 64
        self.bits = np.zeros((int(n), (self.nbits + 7) // 8), dtype=np.uint8)
        self.dense = np.zeros((int(n), int(self.dense_idx.size), 8, 8), dtype=np.float16)
        # Contiguous runs of binary planes: (first plane, run length, offset in the packed plane order).
        runs = np.split(self.binary_idx, np.flatnonzero(np.diff(self.binary_idx) != 1) + 1)
        offs = np.cumsum([0] + [r.size for r in runs[:-1]])
        self.runs = [(int(r[0]), int(r.size), int(o)) for r, o in zip(runs, offs, strict=True)]

    def __len__(self) -> int:
        return self.shape[0]

    def __array__(self, *_a: Any, **_k: Any) -> np.ndarray:
        raise TypeError("PackedPlanes refuses a whole-window unpack; use take_rows(idx)")

    @property
    def nbytes(self) -> int:
        return int(self.bits.nbytes + self.dense.nbytes)

    def put(self, offset: int, rows: np.ndarray, *, where: str, src_rows: np.ndarray | None = None) -> None:
        """Verify and pack ``rows`` (k, C, 8, 8) float16 at ``offset``; ``src_rows`` names them in ``where``."""
        rows = np.asarray(rows)
        if rows.dtype != np.float16 or rows.shape[1:] != self.shape[1:]:
            raise PackedRowsRefused(f"{where}: x rows {rows.dtype}{rows.shape[1:]} are not float16{self.shape[1:]}")
        binary = rows[:, self.binary_idx]
        u = binary.view(np.uint16)
        bad = ~((u == _F16_ZERO) | (u == _F16_ONE))
        if bad.any():
            r, p = np.argwhere(bad.reshape(bad.shape[0], bad.shape[1], -1).any(axis=2))[0]
            vals = sorted({float(v) for v in binary[r, p].ravel()})[:6]
            raise PackedRowsRefused(f"{where}: row {_name(src_rows, r)} (window offset {int(offset + r)}) plane "
                                    f"{int(self.binary_idx[p])} is declared binary but holds {vals} "
                                    f"(bit patterns other than 0x0000 / 0x3C00); refusing to pack")
        k = rows.shape[0]
        if k == 0:   # a shard whose games are all held out selects no train rows: a valid, empty write
            return
        self.bits[offset:offset + k] = np.packbits((u == _F16_ONE).reshape(k, -1), axis=1, bitorder="little")
        self.dense[offset:offset + k] = rows[:, self.dense_idx]

    def take_rows(self, idx: Any) -> np.ndarray:
        idx = _rows_index(idx)
        k = int(idx.size)
        flat = np.unpackbits(self.bits[idx].reshape(k, self.bits.shape[1]), axis=1, count=self.nbits, bitorder="little")
        flat = flat.reshape(k, self.binary_idx.size, 64)
        out = np.empty((k, self.planes, 8, 8), dtype=np.float16)
        o16 = out.view(np.uint16).reshape(k, self.planes, 64)
        for first, size, off in self.runs:   # bit b -> float16 bits b * 0x3C00 (0.0 or 1.0 exactly)
            np.multiply(flat[:, off:off + size], _F16_ONE, out=o16[:, first:first + size], dtype=np.uint16,
                        casting="unsafe")
        out[:, self.dense_idx] = self.dense[idx].reshape(k, self.dense_idx.size, 8, 8)
        return out

    def __getitem__(self, key: Any) -> np.ndarray:
        if isinstance(key, slice):
            return self.take_rows(np.arange(*key.indices(self.shape[0])))
        return self.take_rows(key)


class PackedMask:
    """``legal_mask`` rows (n, P) uint8 holding exactly 0 / 1, as bits."""

    def __init__(self, n: int, size: int) -> None:
        self.size = int(size)
        self.shape = (int(n), self.size)
        self.dtype = np.dtype(np.uint8)
        self.bits = np.zeros((int(n), (self.size + 7) // 8), dtype=np.uint8)

    def __len__(self) -> int:
        return self.shape[0]

    def __array__(self, *_a: Any, **_k: Any) -> np.ndarray:
        raise TypeError("PackedMask refuses a whole-window unpack; use take_rows(idx)")

    @property
    def nbytes(self) -> int:
        return int(self.bits.nbytes)

    def put(self, offset: int, rows: np.ndarray, *, where: str, src_rows: np.ndarray | None = None) -> None:
        rows = np.asarray(rows)
        if rows.dtype != np.uint8 or rows.shape[1:] != self.shape[1:]:
            raise PackedRowsRefused(f"{where}: legal_mask rows {rows.dtype}{rows.shape[1:]} are not "
                                    f"uint8{self.shape[1:]}")
        bad = rows > 1
        if bad.any():
            r, c = np.argwhere(bad)[0]
            raise PackedRowsRefused(f"{where}: legal_mask row {_name(src_rows, r)} (window offset {int(offset + r)}) entry {int(c)} "
                                    f"is {int(rows[r, c])}, not 0/1; refusing to pack")
        self.bits[offset:offset + rows.shape[0]] = np.packbits(rows, axis=1, bitorder="little")

    def take_rows(self, idx: Any) -> np.ndarray:
        idx = _rows_index(idx)
        k = int(idx.size)
        return np.ascontiguousarray(
            np.unpackbits(self.bits[idx].reshape(k, self.bits.shape[1]), axis=1, count=self.size, bitorder="little"))

    def __getitem__(self, key: Any) -> np.ndarray:
        if isinstance(key, slice):
            return self.take_rows(np.arange(*key.indices(self.shape[0])))
        return self.take_rows(key)


PACKED_TYPES = (PackedPlanes, PackedMask)


def take(v: Any, idx: Any) -> np.ndarray:
    """``np.asarray(v)[idx]`` for a dense array; the exact rebuild for a packed one."""
    if isinstance(v, PACKED_TYPES):
        return v.take_rows(idx)
    return np.asarray(v)[idx]


PER_ROW_CHUNK = 8192


def per_row(v: Any, fn: Any, chunk: int = PER_ROW_CHUNK) -> np.ndarray:
    """``fn(np.asarray(v))`` for a row-wise ``fn``; a packed ``v`` is rebuilt and reduced in bounded row chunks,
    so a whole-window consumer (a summary, a count) never unpacks the whole window at once."""
    if not isinstance(v, PACKED_TYPES):
        return fn(np.asarray(v))
    n = int(v.shape[0])
    parts = [np.asarray(fn(v.take_rows(np.arange(lo, min(lo + chunk, n))))) for lo in range(0, n, chunk)]
    return np.concatenate(parts) if parts else np.asarray(fn(v.take_rows(np.arange(0))))


def window_bytes(rows: dict[str, Any]) -> int:
    return int(sum(int(getattr(v, "nbytes", 0)) for k, v in rows.items() if not str(k).startswith("_")))
