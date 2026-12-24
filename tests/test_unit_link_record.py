"""The record of the SL base's distance cell names the values and the digests that scripts/unit_link.py holds."""

from __future__ import annotations

import json
import re
from pathlib import Path

from scripts import unit_link as u

RECORD = Path(__file__).resolve().parents[1] / "docs/experiments/2026-12-24-unit-link.md"


def test_the_record_names_the_registered_values():
    text = RECORD.read_text(encoding="utf-8")
    for digest in (*u.NETS.values(), u.BOOK[1], u.VP_DIGEST):
        assert digest in text
    table = dict(re.findall(r"^\| `(\w+)` \| `(.+?)` \|", text, re.M))
    assert {k: json.loads(x) for k, x in table.items()} == json.loads(json.dumps({
        "CHUNKS": u.CHUNKS, "COMMON": u.COMMON, "UPPER": u.UPPER, "PANEL": u.PANEL, "USUAL": u.USUAL, "BAND": u.BAND, "STEPS": u.STEPS,
        "NET_TERM": u.NET_TERM, "LAW": u.LAW, "LAW_SE": round(u.LAW_SE, 2), "PACE": u.PACE, "DYING_LEFT": u.DYING_LEFT,
        "ZONES": [z[0] for z in u.ZONES[:2]]}))
