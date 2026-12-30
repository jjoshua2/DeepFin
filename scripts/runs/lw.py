"""The bridge of the plan for the time after A-2175: ``LV``, if LS's closing reading is below its limit and no stage with a change is ready. Four links in four days, without a reading on
the way. The record named below says when it may be used."""

from __future__ import annotations

from typing import Any

from scripts.runs.lv import after

TABLE: dict[str, Any] = after("LW", "docs/experiments/2026-12-29-rl-long-line-bridge.md", [None, 30.0], links=4, days=4, readings=[])
