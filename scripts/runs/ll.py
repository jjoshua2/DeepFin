"""The long line: VP's main line A goes on unchanged from its generation 495, in links of 120 generations. The record named below says why."""

from __future__ import annotations

from typing import Any

SETTINGS: dict[str, Any] = {"sims": 100, "fast_sims": 16, "collect_procs": 6, "gumbel_leaf_cache_entries": 0, "resign_threshold": -0.93,
                            "value_search_weight": 0.0}

TABLE: dict[str, Any] = {
    "name": "LL", "record": "docs/experiments/2026-12-23-rl-scratch-long-line.md", "smoke_waived": True,
    "parent": {"kind": "VP", "line": "A", "chosen_by": "rule"},
    "base_settings": SETTINGS, "run_change": {},
    "chain": {"links": 14, "days": 9, "readings": [{"generations": 480, "least": 40.0}, {"generations": 480, "least": 30.0}], "band": [0.45, 0.58]},
    "control": "A",
    "lines": {"A": {"generations": 120, "change": {},
                    "limits": {"measured_at": {"fork": SETTINGS, "line": SETTINGS}, "calls": {"least": 0.8, "most": 1.25}, "full_visits_min": 0.95}}},
    "value_drift": None,
    "disk": {"floor_gib": 40, "claim_min_gib": 120},
    "panel": {"book": {"file": "openings_ll/panel_2400.jsonl", "sha256": "6b2e1c6921f4988fbc523626cf14ca913efeaaf7f8667341c0895907e015f5c4"},
              "ladder": ["n512", "n768", "n1024", "n1536", "n2048", "n3072", "n4096"], "start_rungs": {"100": "n768", "256": "n1536"},
              "pilot_chunks": [16, 17], "order": []}}
