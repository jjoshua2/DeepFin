"""One fault planted in the way back; the walks named beside it must fail, and no other. This branch only.

    python -u tests/planted_way_back.py <none|idle|stays|counted>
"""
from __future__ import annotations

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEALED, CLOSED = "test_back_from_a_sealed_link", "test_back_from_a_link_that_stopped_for_good_and_was_closed"
FAULTS: dict[str, tuple[str, str, str, set[str]] | None] = {
    "none": None,
    # the next link does not know what players that stay leave behind
    "idle": ("scripts/vm_checks.py", "for name in (PLAYERS_ENDED, PLAYERS_IDLE):", "for name in (PLAYERS_ENDED,):", {SEALED, CLOSED}),
    # LQ's block is taken for one whose players stay
    "stays": ("scripts/run_block.py", 'return (start.get("block") or {}).get("stays")', 'return "at_seal" if (start.get("block") or {}).get("trainer_first") else None', {SEALED, CLOSED}),
    # a closed link is counted as if it had come to its end
    "counted": ("scripts/run_chain.py", "    if not os.path.lexists(run / CLOSED):\n        return si\n", "    if True:\n        return si\n", {CLOSED}),
}

fault, wanted = FAULTS[sys.argv[1]], set()
if fault is not None:
    file, there, instead, wanted = fault
    text = (ROOT / file).read_text()
    assert text.count(there) == 1, (file, text.count(there))
    (ROOT / file).write_text(text.replace(there, instead))
subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=short", "--durations=0", "--durations-min=1", "--junitxml=out.xml", "tests/test_run_way_back.py"], cwd=ROOT, check=False)
cases = list(ET.parse(ROOT / "out.xml").getroot().iter("testcase"))
bad = {c.get("name") for c in cases if c.find("failure") is not None or c.find("error") is not None}
print("SECONDS IN ALL", round(sum(float(c.get("time") or 0) for c in cases), 1), "FAILED", sorted(map(str, bad)), "WANTED", sorted(wanted))
raise SystemExit(len(cases) != 2 or bad != wanted)
