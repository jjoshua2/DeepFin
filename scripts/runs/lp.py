"""The long line after LM's last link, unchanged: a chain that begins anew there, with a fork, days and readings of its own. The record
named below says why, and what happens when the line has stopped growing instead."""

from __future__ import annotations

from typing import Any

from scripts.runs.lm import TABLE as LM

TABLE: dict[str, Any] = {
    **LM, "name": "LP", "record": "docs/experiments/2026-12-24-rl-long-line-after-2175.md",
    "parent": {"kind": "LM-13", "line": "A", "chosen_by": "anew", "last_reading": [30.0, None]},
    "chain": {**LM["chain"], "links": 23, "days": 14, "readings": [{"generations": 1080, "least": 30.0}, {"generations": 1680, "least": 30.0}]},
    "panel": {**LM["panel"], "start_rungs": {"100": "n2048", "256": "n3072"}}}
