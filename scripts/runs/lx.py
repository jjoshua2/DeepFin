"""The bridge of the plan for the time after A-2175, one reading later: ``LW``'s table from the end of LV's ninth link, if LV's reading at A-3255 is below its limit and no stage with a
change is ready. Six links, not four: as many as a stage has from there. The record named below says when it may be used."""

from __future__ import annotations

from typing import Any

from scripts.runs.lw import TABLE as LW

TABLE: dict[str, Any] = {**LW, "name": "LX", "record": "docs/experiments/2026-12-30-rl-long-line-bridge-at-3255.md", "parent": {**LW["parent"], "kind": "LV-09"},
                         "chain": {**LW["chain"], "links": 6}}
