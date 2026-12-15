"""Syzygy rule provenance of rows in the mutable training window.

Workers and the server compactor emit a single rule per shard. Replay writes
have different boundaries, and a sibling can import a random subset of a
mixed export. Keep one byte per pending row, persist *names* in row order,
and keep this bookkeeping out of the shuffle pool and training tensors.
"""
from __future__ import annotations

from collections import Counter
from itertools import pairwise
from typing import Any

import numpy as np

from chess_anti_engine.utils.syzygy_config import SYZYGY_OUTCOME_MODES

from .shard import ReplayShardMeta, ShardMeta

ROW_MODES = "_replay_syzygy_modes"
# Zero is also the fill for untagged, pre-provenance rows. "none" explicitly
# means a worker without a tablebase path, distinct from missing metadata.
# finalize._outcome_rule can rescore with a separate table set even when
# the generating worker had no tablebase. Preserve the compound stamp.
_WORKER_RULES = ("none", *SYZYGY_OUTCOME_MODES)
MODES = ("legacy_none", *_WORKER_RULES, "unknown",
         *(f"{rule}+rule_aware" for rule in _WORKER_RULES))


def _code(mode: object) -> int:
    if mode is None:
        return 0
    if isinstance(mode, str) and mode in MODES:
        return MODES.index(mode)
    return MODES.index("unknown")


def _runs(meta: dict[str, Any], rows: int) -> list[tuple[int, int]]:
    """Validate runs against the measured row count, ignoring claimed positions."""
    mode = meta.get("syzygy_outcome_mode")
    runs = meta.get("replay_syzygy_outcome_runs")
    if runs is None:
        return [(_code(mode), rows)]
    result = []
    end = 0
    if mode is None and isinstance(runs, list):
        for run in runs:
            if not isinstance(run, (list, tuple)) or len(run) != 2:
                break
            name, count = run
            if type(count) is not int or count <= 0 or end + count > rows:
                break
            result.append((_code(name), count))
            end += count
        else:
            if end == rows:
                return result
    # Inconsistent metadata cannot establish the label rules for these rows.
    return [(_code("unknown"), rows)]


def row_modes(meta: dict[str, Any], rows: int) -> np.ndarray:
    codes = np.empty(rows, dtype=np.uint8)
    start = 0
    for code, count in _runs(meta, rows):
        codes[start:start + count] = code
        start += count
    return codes


def restored_counts(meta: dict[str, Any], rows: int) -> dict[str, int]:
    """Read only metadata, without expanding untrusted on-disk row counts."""
    counts: Counter[str] = Counter()
    for code, count in _runs(meta, rows):
        counts[MODES[code]] += count
    return counts


def replay_meta(codes: np.ndarray) -> ShardMeta:
    """Keep the original scalar where possible. Mixed shards need ordered runs."""
    n = len(codes)
    changes = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    if not changes.size:
        mode = MODES[int(codes[0])] if n and codes[0] else None
        return ShardMeta(positions=n, syzygy_outcome_mode=mode)
    edges = [0, *changes.tolist(), n]
    return ReplayShardMeta(
        positions=n,
        replay_syzygy_outcome_runs=[
            (MODES[int(codes[i])], j - i) for i, j in pairwise(edges)
        ],
    )


def mode_counts(codes: np.ndarray) -> dict[str, int]:
    return {MODES[i]: int(count) for i, count in enumerate(np.bincount(codes)) if count}
