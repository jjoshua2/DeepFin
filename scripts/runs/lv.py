"""Form A of the plan for the time after A-2175 (docs/experiments/2026-12-24-rl-long-line-after-2175.md): the long line goes on as ``LS`` runs, in a chain that begins anew at LS's last
link, with the plan's days and readings. The record named below says when it may be used. ``LW`` is the bridge, for a closing reading below the limit."""

from __future__ import annotations

from typing import Any

from scripts.runs.lp import TABLE as LP
from scripts.runs.ls import TABLE as LS


def after(name: str, record: str, last_reading: list[float | None], **chain: Any) -> dict[str, Any]:
    """LS's table from the end of its fourth link on, as a chain of its own. ``chain``: what differs there from the plan's form A."""
    return {**LS, "name": name, "record": record, "parent": {"kind": "LS-04", "line": "A", "chosen_by": "anew", "last_reading": last_reading},
            "chain": {**LP["chain"], **chain}, "panel": LP["panel"]}


TABLE: dict[str, Any] = after("LV", "docs/experiments/2026-12-29-rl-long-line-goes-on.md", [30.0, None])
