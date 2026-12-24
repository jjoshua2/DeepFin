"""The long line from LM's second link on, at a newer pin. Recipe, readings, limits and openings are LM's. The record named below says what
the pin brings, what a later one may bring without another table, and when ``PLAYERS`` becomes 8."""

from __future__ import annotations

from typing import Any

from scripts.runs.lm import TABLE as LM

PLAYERS = 6


def table(players: int) -> dict[str, Any]:
    """LM's from A-855 on with so many players a generation: 6 as LM, or 8."""
    line, base = LM["lines"]["A"], LM["base_settings"]
    at = line["limits"]["measured_at"]
    more = {} if players == base["collect_procs"] else {"collect_procs": players}
    return {
        **LM, "name": "LO", "record": "docs/experiments/2026-12-24-rl-long-line-newer-pin.md",
        "parent": {"kind": "LM-02", "line": "A", "chosen_by": "continues"},
        "run_change": {**LM["run_change"], **more},
        "chain": {**LM["chain"], "links": 11},
        "lines": {"A": {**line, "limits": {**line["limits"], "measured_at": {**at, "line": {**at["line"], **more}}}}}}


TABLE: dict[str, Any] = table(PLAYERS)
