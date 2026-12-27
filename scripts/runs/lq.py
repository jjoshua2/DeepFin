"""The long line from the end of LO's fourth link on, with everything that shortens a generation switched on together, as the test of 2026-12-27 timed it, in blocks of twelve. One part of
it, ``older_net``, changes the recipe: every generation is played by the net of the one before the last. All else is LO's. The record named below says so, and how the line goes back."""

from __future__ import annotations

from typing import Any

from scripts.runs.lo import TABLE as LO

LINKS = 7  # of 120 generations, to A-2175, where LO's end too. The line's permit says it
TABLE: dict[str, Any] = {
    **LO, "name": "LQ", "record": "docs/experiments/2026-12-27-rl-long-line-whole-set.md",
    "parent": {"kind": "LO-04", "line": "A", "chosen_by": "continues"},
    "run_change": {**LO["run_change"], "forward_helpers": False},
    "chain": {**LO["chain"], "links": LINKS + 1},  # a table has links for both readings, also when the line has held the first one already
    "seal_beside_ends": True,
    "block": {"generations": 12, "lanes": 1, "players_ahead": True, "older_net": True, "trainer_first": True}}
