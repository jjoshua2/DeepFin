"""The record of the block against early Lc0 nets names the values and the digests that scripts/early_nets.py holds."""

from __future__ import annotations

import json
import re
from pathlib import Path

from scripts import early_nets as e

RECORD = Path(__file__).resolve().parents[1] / "docs/experiments/2026-12-24-early-lc0-nets.md"


def test_the_record_names_the_registered_values():
    text = RECORD.read_text(encoding="utf-8")
    for digest in (*(d for _, d in e.NETS.values()), e.BOOK_SHA):
        assert digest in text
    table = dict(re.findall(r"^\| `(\w+)` \| `(.+?)` \|", text, re.M))
    names = ("OPENINGS", "SEARCHES", "C", "FPU", "OWN_TEMPERATURE", "RUNG", "MAX_PLIES", "AGREE", "GAMES", "PUBLISHED_ZONES", "CAP_MIB", "NEED_MIB")
    assert {k: json.loads(x) for k, x in table.items()} == json.loads(json.dumps({k: getattr(e, k) for k in names}))


def test_the_record_names_every_word():
    text = RECORD.read_text(encoding="utf-8")
    source = Path(e.__file__).read_text(encoding="utf-8")
    words = set(re.findall(r'"([A-Z][A-Z ]{5,})"', source))
    assert words == {"UNREAD", "LESS FROM A GAME", "MORE FROM A GAME", "FOUR TIMES AS MUCH FROM A GAME", "LEVEL AT EQUAL WORK", "CARD USE", "MORE FROM A ROW"}
    assert all(f"| **{w}** |" in text for w in words)
