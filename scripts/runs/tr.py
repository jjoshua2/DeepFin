"""Today's side of the repeat of the test of players that begin beside the learn step: the long line's own table, for some generations after its second link, on a copy. That link
had no reading of its own, so the copy goes on in the line's chain. The record named below says why."""

from __future__ import annotations

from typing import Any

from scripts.runs.lo import TABLE as LO

GENERATIONS = 15  # more than the test plays: with its last one a link ends for good, and it could not be paused


def side(name: str, record: str, **more: Any) -> dict[str, Any]:
    """LO's table from the end of its second link on. It is timed and then thrown away. More links than LO's, because so short ones would else end before its last reading; only
    the first is ever made."""
    return {
        **LO, "name": name, "record": record, "parent": {"kind": "LO-02", "line": "A", "chosen_by": "continues"},
        "chain": {**LO["chain"], "links": sum(r["generations"] for r in LO["chain"]["readings"]) // GENERATIONS},
        "lines": {"A": {**LO["lines"]["A"], "generations": GENERATIONS}}, **more}


TABLE: dict[str, Any] = side("TR", "docs/experiments/2026-12-26-beside-play-again-today.md")
