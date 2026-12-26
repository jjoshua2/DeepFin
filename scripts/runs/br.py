"""The other side of that repeat: the same generations in blocks of three, whose players load ahead and begin beside the learn step, with the older net."""

from __future__ import annotations

from typing import Any

from scripts.runs.tr import side

TABLE: dict[str, Any] = side("BR", "docs/experiments/2026-12-26-beside-play-again.md",
                             block={"generations": 3, "lanes": 1, "players_ahead": True, "older_net": True})
