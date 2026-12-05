#!/usr/bin/env python3
"""Collect eight-chunk accumulating trajectories for the budget screen.

The search was always two-walker PUCT with 2,048 simulations per chunk and eight
chunks. ⚑ That walker pool is deleted (#1786), so `main` now REFUSES to run
(`WALKER_PATH_DELETED`) and the collection code is gone. The banked trajectories
stay readable (the analyzer is unchanged; `repair_resume_bank` and `GroupIndex`
remain for bank hygiene). A new collection needs a new experiment record that
chooses its search path: substituting UseVL or classic Gumbel here would
silently change the intervention the existing bank measured.  Shorter total horizons are counterfactual labels applied later; they
are never passed into search, so all compared horizons share identical prefix
states.  Only complete trajectories are appended.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


SCHEMA = "deepfin.varying_budget_trajectory.v1"
CHUNK_SIMS = 2048
MAX_CHUNKS = 8
WALKERS = 2  # what the banked trajectories recorded; the path itself is deleted (#1786)
WALKER_PATH_DELETED = (
    "collect_varying_budget_trajectories: refusing to run -- the two-walker PUCT path "
    "this collector's banked trajectories used is deleted (#1786). The bank stays readable; "
    "a new collection needs a new experiment record that chooses its search path."
)


class GroupIndex:
    """Accept only explicit, unambiguous source-game identities."""

    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            keys = [str(value) for value in data["key"]]
            found = np.asarray(data["found"], dtype=bool)
            game_id = np.asarray(data["game_id"], dtype=np.int64)
            self.canonical = all(name in data for name in ("has_game_id", "source_cluster_ambiguous", "src_shard"))
            if not self.canonical:
                self._groups: dict[str, str] = {}
                return
            has_id = np.asarray(data["has_game_id"], dtype=bool)
            ambiguous = np.asarray(data["source_cluster_ambiguous"], dtype=bool)
            shards = [str(value).strip() for value in data["src_shard"]]
            snapshot = str(np.asarray(data["snapshot"]).reshape(-1)[0]) if "snapshot" in data else str(path.resolve())
        self._groups = {
            key: "\0".join((snapshot, shards[index], str(int(game_id[index]))))
            for index, key in enumerate(keys)
            if found[index] and has_id[index] and not ambiguous[index]
            and game_id[index] >= 0 and shards[index]
        }

    def lookup(self, key: str) -> str | None:
        return self._groups.get(str(key))


def repair_resume_bank(path: Path) -> set[str]:
    """Atomically retain only complete, nonduplicated eight-row trajectories."""
    if not path.exists():
        return set()
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    order: list[str] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for line_number, text in enumerate(lines, 1):
        if not text.strip():
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError as exc:
            if any(line.strip() for line in lines[line_number:]):
                raise SystemExit(f"invalid JSON before bank tail at line {line_number}") from exc
            break
        if not isinstance(row, dict) or row.get("schema") != SCHEMA or not row.get("key"):
            raise SystemExit(f"unexpected resume row at line {line_number}")
        key = str(row["key"])
        if key not in grouped:
            order.append(key)
        grouped[key].append(row)
    kept: list[dict[str, Any]] = []
    complete: set[str] = set()
    for key in order:
        rows = grouped[key]
        chunks: list[int] = []
        for row in rows:
            chunk = row.get("chunk")
            if isinstance(chunk, bool) or not isinstance(chunk, int):
                chunks = []
                break
            chunks.append(chunk)
        if len(rows) == MAX_CHUNKS and sorted(chunks) == list(range(1, MAX_CHUNKS + 1)):
            kept.extend(sorted(rows, key=lambda row: int(row["chunk"])))
            complete.add(key)
    temp = path.with_name(f".{path.name}.repair-{os.getpid()}")
    try:
        with temp.open("x", encoding="utf-8") as handle:
            for row in kept:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()
    return complete


def main() -> None:
    raise SystemExit(WALKER_PATH_DELETED)


if __name__ == "__main__":
    main()
