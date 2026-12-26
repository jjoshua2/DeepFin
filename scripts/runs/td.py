"""Today's side of the test of players that begin beside the learn step: the long line's own table, for eight generations on a copy. The record named below says why."""

from __future__ import annotations

from typing import Any

from scripts.runs.lo import TABLE as LO

GENERATIONS = 8


def side(name: str, record: str, **more: Any) -> dict[str, Any]:
    """LO's table, begun anew at the end of its first link, whose reading said that the line grows. No reading of its own: it is timed and then thrown away."""
    return {
        **LO, "name": name, "record": record,
        "parent": {"kind": "LO-01", "line": "A", "chosen_by": "anew", "last_reading": [30.0, None]},
        "chain": {**LO["chain"], "links": 2, "days": 2, "readings": []},
        "lines": {"A": {**LO["lines"]["A"], "generations": GENERATIONS}}, **more}


TABLE: dict[str, Any] = side("TD", "docs/experiments/2026-12-26-beside-play-on-the-card-today.md")
