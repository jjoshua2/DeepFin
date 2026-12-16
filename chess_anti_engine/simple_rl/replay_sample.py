"""The replay diagnostic's source-row selection, shared by the loader and the evaluator."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from chess_anti_engine.simple_rl.common import seed_for

# Trained rows measured after each phase, per window generation (the eval-mode reading set beside the held-out rows).
TRAIN_SAMPLE_ROWS = 4096
# Per source, sampled row indices and original, untransformed rows in shard order.
TrainedRows = dict[int, tuple[np.ndarray, dict[str, np.ndarray]]]


def trained_group(shards: list[Path], held: list[np.ndarray], *, generation: int, source: int,
                  seed: int, max_rows: int = TRAIN_SAMPLE_ROWS) -> tuple[list[tuple[Path, np.ndarray]], np.ndarray]:
    """Select the diagnostic sample without touching the training RNG or reading any shard payloads."""
    trainable = np.flatnonzero(~np.concatenate(held))
    rng = np.random.default_rng(seed_for(seed, "replay-trained-rows", generation, source))
    pick = np.sort(rng.choice(trainable, size=min(int(max_rows), trainable.size), replace=False))
    chosen = np.zeros(sum(h.size for h in held), dtype=bool)
    chosen[pick] = True
    group, start = [], 0
    for s, h in zip(shards, held, strict=True):
        group.append((s, chosen[start:start + h.size]))
        start += h.size
    return group, pick
