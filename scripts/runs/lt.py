"""``LS``, if the line takes it only one link later. The record named below holds its values."""

from __future__ import annotations

from typing import Any

from scripts.runs.ls import after

TABLE: dict[str, Any] = after("LT", "docs/experiments/2026-12-28-rl-long-line-job-stays-later.md", 4)
