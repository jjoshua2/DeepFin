"""The long line from A-3255 on with a shorter generation: ``LV``'s table from the end of its ninth link on, with the two settings of the next pin's record that a table asks for, the leaf
cache and ``drop_unread``. It takes over LV's chain with its days and its second reading. The record named below says when it may be used, and ``LZ`` is the way back."""

from __future__ import annotations

from typing import Any

from scripts.runs.lv import TABLE as LV

CACHE = 16384  # answers of the net that each player keeps
A = LV["lines"]["A"]
MEASURED = A["limits"]["measured_at"]

TABLE: dict[str, Any] = {
    **LV, "name": "LY", "record": "docs/experiments/2026-12-31-rl-long-line-faster.md",
    "parent": {"kind": "LV-09", "line": "A", "chosen_by": "continues"},
    "run_change": {**LV["run_change"], "gumbel_leaf_cache_entries": CACHE, "drop_unread": True},
    "lines": {"A": {**A, "limits": {**A["limits"], "measured_at": {**MEASURED, "line": {**MEASURED["line"], "gumbel_leaf_cache_entries": CACHE}}}}}}
