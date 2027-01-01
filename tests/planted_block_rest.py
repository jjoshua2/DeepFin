"""Faults planted in the card's rest (block.rest_s); the tests must see each. This branch only."""
from __future__ import annotations

import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG, LIMIT_S = ROOT / "out.log", 900
REST, LEARN, VN, PHASE, BLOCK, CHECKS, TABLE = ("chess_anti_engine/simple_rl/card_rest.py", "chess_anti_engine/simple_rl/learn.py", "scripts/rl_vn_phase.py", "scripts/rl_run_phase.py", "scripts/run_block.py",
                                                "scripts/run_checks.py", "scripts/run_table.py")
FAULTS = [
    ("any job may be asked", VN, "            if block is None or leaving is None:\n", "            if False:\n"),
    ("the audit lets a missing record pass", CHECKS, '        require(said.get("asked_s") == asked,', '        if not said:\n            return None\n        require(said.get("asked_s") == asked,'),
    ("the audit lets another length pass", CHECKS, 'require(said.get("asked_s") == asked,', "require(bool(said),"),
    ("a rest that nobody asked for passes", CHECKS, '            require(not said, f"line {self.line}: the card rested', '            require(True, f"line {self.line}: the card rested'),
]


def failed() -> set[str]:
    out = ROOT / "out.xml"
    out.unlink(missing_ok=True)
    began = time.monotonic()
    try:
        subprocess.run([sys.executable, "-u", "-m", "pytest", "-v", "--tb=line", f"--junitxml={out}", "tests/test_card_rest.py"], cwd=ROOT, check=False, stdout=LOG.open("w"), timeout=LIMIT_S)
    except subprocess.TimeoutExpired:
        return {f"HANGS for {LIMIT_S} s in " + LOG.read_text().splitlines()[-1]}
    print("seconds", round(time.monotonic() - began, 1), flush=True)
    cases = list(ET.parse(out).getroot().iter("testcase"))
    assert len(cases) > 30, len(cases)
    return {str(c.get("name")) for c in cases if c.find("failure") is not None or c.find("error") is not None}


part, parts = int(sys.argv[1]), int(sys.argv[2])
assert not (bad := failed()), (bad, LOG.read_text()[-6000:])
missed = []
mine = FAULTS[part::parts]
for name, file, there, instead in mine:
    at = ROOT / file
    text = at.read_text()
    assert text.count(there) == 1, (name, text.count(there))
    at.write_text(text.replace(there, instead))
    seen = failed()
    at.write_text(text)
    print("SEEN" if seen else "MISSED", name, sorted(seen), flush=True)
    missed += [] if seen else [name]
print("FAULTS", len(mine), "MISSED", missed)
raise SystemExit(bool(missed))
