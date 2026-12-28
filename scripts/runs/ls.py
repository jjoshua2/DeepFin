"""The long line with one job for each block: LQ's table after its third link, with ``trainer_holds`` and ``stays`` in its blocks. No game, row or net changes. The record named below
says when it may be used, and how the line goes back. ``LT`` is the same after LQ's fourth link."""

from __future__ import annotations

from typing import Any

from scripts.runs.lq import TABLE as LQ
from scripts.runs.st import STAYS


def after(name: str, record: str, link: int) -> dict[str, Any]:
    """LQ's table under another name from the end of its ``link``th link on."""
    return {**LQ, "name": name, "record": record, "parent": {"kind": f"LQ-{link:02d}", "line": "A", "chosen_by": "continues"}, "block": STAYS}


TABLE: dict[str, Any] = after("LS", "docs/experiments/2026-12-28-rl-long-line-job-stays.md", 3)
