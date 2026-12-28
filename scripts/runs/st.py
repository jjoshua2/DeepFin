"""Card test 2 of the job that stays: the long line's own table with that switched on, after its first link, on a copy. The test plays the first generations of its first block, five
or more. The line has made the same ones with a job for each, so its sealed files say what they must be. The record named below holds the rule."""

from __future__ import annotations

from typing import Any

from scripts.runs.lq import TABLE as LQ

GENERATIONS = 15  # more than the test plays, as in runs/tw.py: with its last one a link ends for good, and it could not be paused
STAYS: dict[str, Any] = {**LQ["block"], "trainer_holds": True, "stays": "at_seal"}  # LQ's blocks, each made by one job whose trainer holds its memory

TABLE: dict[str, Any] = {
    **LQ, "name": "ST", "record": "docs/experiments/2026-12-28-job-stays.md", "parent": {"kind": "LQ-01", "line": "A", "chosen_by": "continues"},
    "chain": {**LQ["chain"], "links": sum(r["generations"] for r in LQ["chain"]["readings"]) // GENERATIONS},  # only the first is ever made
    "lines": {"A": {**LQ["lines"]["A"], "generations": GENERATIONS}},
    "block": STAYS}
