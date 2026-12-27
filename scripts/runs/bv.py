"""The other set that this test can time against today's setting: the same as BW without the older net. The players load ahead beside the learn step and wait for the newest net, their
collect is sealed while they still end, and they have none of torch's compile helpers. No game changes. It is played in BW's place if the older net cannot pay."""

from __future__ import annotations

from typing import Any

from scripts.runs.lo import TABLE as LO
from scripts.runs.tw import side

TABLE: dict[str, Any] = side("BV", "docs/experiments/2026-12-26-beside-play-smaller-set.md", run_change={**LO["run_change"], "forward_helpers": False}, seal_beside_ends=True,
                             block={"generations": 3, "lanes": 1, "players_ahead": True})
