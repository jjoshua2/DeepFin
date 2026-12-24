"""The long line with the compiled forward: LL goes on from the end of its first link, and its network runs as one that torch compiled.
The rows, the readings, the limits and the openings are LL's. The record named below says why."""

from __future__ import annotations

from typing import Any

from scripts.runs.ll import TABLE as LL

TABLE: dict[str, Any] = {
    **LL, "name": "LM", "record": "docs/experiments/2026-12-24-rl-long-line-compiled-forward.md",
    "parent": {"kind": "LL-01", "line": "A", "chosen_by": "continues"},
    "run_change": {"forward_form": "lean16_compiled"},
    "chain": {**LL["chain"], "links": 13}}
