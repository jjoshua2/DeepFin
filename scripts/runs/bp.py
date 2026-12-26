"""The other side of that test: the same eight generations in two blocks, whose players load ahead and begin beside the learn step, with the older net."""

from __future__ import annotations

from typing import Any

from scripts.runs.td import side

TABLE: dict[str, Any] = side("BP", "docs/experiments/2026-12-26-beside-play-on-the-card.md",
                             block={"generations": 4, "lanes": 1, "players_ahead": True, "older_net": True})
