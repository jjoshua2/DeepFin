"""The way back of the long line from ``LY`` once that has sealed a generation: ``LV``'s values again, without the leaf cache and with the work that nobody reads, after LY's first link. The
record named below says when it may be used. After a later link of LY ``parent.kind`` is another one, by a dated amendment there."""

from __future__ import annotations

from typing import Any

from scripts.runs.lv import TABLE as LV
from scripts.runs.ly import CACHE, MEASURED, A

TABLE: dict[str, Any] = {
    **LV, "name": "LZ", "record": "docs/experiments/2026-12-31-rl-long-line-faster-back.md",
    "parent": {"kind": "LY-01", "line": "A", "chosen_by": "continues"},
    "base_settings": {**LV["base_settings"], "gumbel_leaf_cache_entries": CACHE},
    "run_change": {**LV["run_change"], "gumbel_leaf_cache_entries": 0, "drop_unread": False},  # both named: a table that leaves them out after LY is refused
    "lines": {"A": {**A, "limits": {**A["limits"], "measured_at": {**MEASURED, "fork": {**MEASURED["fork"], "gumbel_leaf_cache_entries": CACHE}}}}}}
