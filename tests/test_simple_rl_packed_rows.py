"""packed_rows: the bit-packed window containers (exact round trip, refusals).

The epoch-level byte identity against the unpacked loader, on a real collect, is in
test_simple_rl_loader_identity.py."""
from __future__ import annotations


import numpy as np
import pytest

from chess_anti_engine.simple_rl.packed_rows import (
    NONBINARY_PLANES,
    PackedMask,
    PackedPlanes,
    PackedRowsRefused,
    take,
)

ENC = "lc0_root_legacy_meta"
DENSE = NONBINARY_PLANES[(ENC, 175)]


def _x(rng: np.random.Generator, n: int) -> np.ndarray:
    x = (rng.random((n, 175, 8, 8)) < 0.3).astype(np.float16)
    for p in DENSE:   # graded planes: any float16 value, including negatives and -0.0
        x[:, p] = rng.integers(-8, 9, (n, 8, 8)).astype(np.float16) / np.float16(8)
    x[0, DENSE[0], 0, 0] = np.float16(-0.0)
    return x


def test_planes_round_trip_bit_for_bit() -> None:
    rng = np.random.default_rng(1)
    x = _x(rng, 300)
    p = PackedPlanes(300, 175, ENC)
    p.put(0, x[:120], where="a")
    p.put(120, x[120:], where="b")
    idx = rng.permutation(300)[:77]
    got = p.take_rows(idx)
    want = x[idx]
    assert got.dtype == want.dtype
    assert got.shape == want.shape
    assert got.flags.c_contiguous
    assert got.tobytes() == want.tobytes()
    assert p[10:20].tobytes() == x[10:20].tobytes()
    assert p.nbytes < x.nbytes / 6


def test_mask_round_trip_and_refusals() -> None:
    rng = np.random.default_rng(2)
    m = (rng.random((50, 1858)) < 0.02).astype(np.uint8)
    pm = PackedMask(50, 1858)
    pm.put(0, m, where="s")
    idx = np.array([3, 1, 49, 0])
    assert pm.take_rows(idx).tobytes() == m[idx].tobytes()
    bad = m.copy()
    bad[7, 9] = 2
    with pytest.raises(PackedRowsRefused, match=r"legal_mask row 107 .* entry 9"):
        PackedMask(50, 1858).put(0, bad, where="s", src_rows=np.arange(100, 150))


@pytest.mark.parametrize("value", [0.5, -0.0, 2.0])
def test_a_declared_binary_plane_that_is_not_exactly_0_or_1_is_refused(value: float) -> None:
    x = _x(np.random.default_rng(3), 20)
    x[5, 3, 2, 2] = np.float16(value)
    with pytest.raises(PackedRowsRefused, match=r"shard_7: row 5 .*plane 3 is declared binary"):
        PackedPlanes(20, 175, ENC).put(0, x, where="shard_7")


def test_an_undeclared_encoding_is_refused_and_a_whole_window_unpack_is_refused() -> None:
    with pytest.raises(PackedRowsRefused, match="no declared non-binary plane set"):
        PackedPlanes(4, 175, "lc0_root")
    with pytest.raises(PackedRowsRefused, match="no declared non-binary plane set"):
        PackedPlanes(4, 146, ENC)
    p = PackedPlanes(4, 175, ENC)
    with pytest.raises(TypeError, match="whole-window unpack"):
        np.asarray(p)
    assert take(np.arange(5), np.array([4, 0])).tolist() == [4, 0]


def test_empty_writes_and_reads_are_valid() -> None:
    """A shard whose games are all held out selects no train rows: put of 0 rows is a no-op, not a crash."""
    rng = np.random.default_rng(3)
    x = _x(rng, 10)
    m = (rng.random((10, 1858)) < 0.1).astype(np.uint8)
    p, pm = PackedPlanes(10, 175, ENC), PackedMask(10, 1858)
    p.put(0, x[:0], where="empty")
    pm.put(0, m[:0], where="empty")
    p.put(0, x, where="a")
    pm.put(0, m, where="a")
    p.put(10, x[:0], where="empty at the end")
    pm.put(10, m[:0], where="empty at the end")
    assert p.take_rows(np.arange(10)).tobytes() == x.tobytes()
    assert pm.take_rows(np.arange(10)).tobytes() == m.tobytes()
    assert p.take_rows(np.arange(0)).shape == (0, 175, 8, 8)
    assert pm.take_rows(np.arange(0)).shape == (0, 1858)


def test_per_row_reduces_a_packed_window_in_chunks_to_the_dense_answer() -> None:
    from chess_anti_engine.simple_rl.packed_rows import per_row

    rng = np.random.default_rng(4)
    x = _x(rng, 50)
    p = PackedPlanes(50, 175, ENC)
    p.put(0, x, where="a")

    def fn(a: np.ndarray) -> np.ndarray:
        return a.reshape(a.shape[0], -1).astype(np.float64).sum(axis=1)

    assert np.array_equal(per_row(p, fn, chunk=7), fn(x))
    assert np.array_equal(per_row(x, fn), fn(x))
