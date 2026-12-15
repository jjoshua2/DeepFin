"""The historical presentation ledger must keep the original game split and row order."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from chess_anti_engine.simple_rl import learn
from chess_anti_engine.simple_rl.common import is_holdout_game


def _scalar(ids: np.ndarray, frac: float) -> np.ndarray:
    return np.asarray([is_holdout_game(int(gid), frac) for gid in ids], dtype=bool)


def test_holdout_mask_matches_scalar_in_row_order() -> None:
    ids = np.array([7, 7, 7, 10, 7, 0, 0, 0, 2**64 - 1, 2**64 - 1, 7], dtype=np.uint64)
    for a in (ids, ids[:0], ids[:1], ids[:3], ids[::-2], np.array([-1, -1, 1, -1]), np.arange(257)):
        for frac in (0.0, 0.05, 0.5, 1.0):
            mask = learn.holdout_mask({"game_id": a}, frac)
            assert mask.dtype == np.bool_
            np.testing.assert_array_equal(mask, _scalar(a, frac))


def test_presentation_histograms_read_once_and_keep_held_counts(tmp_path: Path) -> None:
    # One game crosses the shard boundary. Another returns after intervening rows.
    ids = np.array([7, 7, 10, 10, 10, 7, 0, 0], dtype=np.int64)
    second = ids[::-1]
    for gen, rows in enumerate((ids, second), start=1):
        shards = tmp_path / f"gen_{gen:04d}" / "collect" / "shards"
        shards.mkdir(parents=True)
        for i, part in enumerate((rows[:3], rows[3:])):
            np.savez_compressed(shards / f"shard_{i:05d}.meta.npz", game_id=part)

    counts = np.arange(1, len(ids) + 1)
    with (patch.object(learn, "_generation_meta", wraps=learn._generation_meta) as read,
          patch.object(learn, "is_holdout_game", wraps=is_holdout_game) as split):
        got = learn.presentation_histograms(tmp_path, {1: counts}, holdout_frac=0.5,
                                            through_generation=3, presentations=2)
    assert read.call_count == 3
    assert split.call_count == 8
    held = _scalar(ids, 0.5)
    assert held.any()
    assert not held.all()
    assert got == {
        "1": {"trainable_rows": int((~held).sum()), "holdout_rows": int(held.sum()),
              "holdout_presented": int(counts[held].sum()), "lifetime_complete": True,
              "histogram": dict(Counter(map(str, counts[~held])))},
        "2": {"trainable_rows": int((~held).sum()), "holdout_rows": int(held.sum()),
              "holdout_presented": 0, "lifetime_complete": True, "histogram": {"0": int((~held).sum())}},
        "3": {"trainable_rows": 0, "holdout_rows": 0, "holdout_presented": 0,
              "lifetime_complete": False, "histogram": {}},
    }


def test_presentation_histograms_recheck_metadata_and_count_lengths(tmp_path: Path) -> None:
    shards = tmp_path / "gen_0001" / "collect" / "shards"
    shards.mkdir(parents=True)
    sidecar = shards / "shard_00000.meta.npz"
    np.savez_compressed(sidecar, game_id=np.array([7, 7, 7], dtype=np.int64))
    counts = {1: np.ones(3, dtype=np.int64)}

    def inspect() -> None:
        learn.presentation_histograms(tmp_path, counts, holdout_frac=0.5, through_generation=1, presentations=1)

    inspect()
    np.savez_compressed(sidecar, game_id=np.array([7, 7], dtype=np.int64))
    with np.testing.assert_raises(IndexError):
        inspect()
    np.savez_compressed(sidecar, unexpected=np.array([7, 7, 7], dtype=np.int64))
    with np.testing.assert_raises(KeyError):
        inspect()


def test_masked_game_id_is_still_rejected() -> None:
    ids = np.ma.array([7, 7, 7], mask=[False, True, False])
    with np.testing.assert_raises(np.ma.MaskError):
        learn.holdout_mask({"game_id": ids}, 0.5)
