"""The other side of that test: the same generations in blocks of three, whose players load ahead and begin beside the learn step, with the older net, once the trainer has made its
first update; whose collects are sealed while the players still end; and whose players have none of torch's compile helpers."""

from __future__ import annotations

from typing import Any

from scripts.runs.lo import TABLE as LO
from scripts.runs.tw import side

TABLE: dict[str, Any] = side("BW", "docs/experiments/2026-12-26-beside-play-whole-set.md", run_change={**LO["run_change"], "forward_helpers": False}, seal_beside_ends=True,
                             block={"generations": 3, "lanes": 1, "players_ahead": True, "older_net": True, "trainer_first": True})
