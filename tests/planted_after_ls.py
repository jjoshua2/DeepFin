"""Faults planted in the way on after LS; the tests named beside each must fail, and no other. This branch only."""
from __future__ import annotations

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANEW = "test_a_chain_that_begins_anew_makes_what_the_next_link_would_have_made"
BACK = {"test_back_from_a_sealed_link", "test_back_from_a_link_that_stopped_for_good_and_was_closed"}
WALKS: dict[str, tuple[tuple[str, str, str] | None, set[str]]] = {
    "none": (None, set()),
    "idle": (("scripts/vm_checks.py", "for name in (PLAYERS_ENDED, PLAYERS_IDLE):", "for name in (PLAYERS_ENDED,):"), {ANEW, *BACK}),
    "tables": (("scripts/run_chain.py", '"tables": tables(ended)}', '"tables": []}'), {ANEW}),
    # the new chain's table forgets the job that stays
    "blocks": (("tests/test_run_way_back.py", '"last_reading": [30.0, None]}, "run_change": {},', '"last_reading": [30.0, None]}, "run_change": {}, "block": LQS,'), {ANEW}),
}
LV, LW, REC, REC2 = "scripts/runs/lv.py", "scripts/runs/lw.py", "docs/experiments/2026-12-29-rl-long-line-goes-on.md", "docs/experiments/2026-12-29-rl-long-line-bridge.md"
RECORDS = [
    (LV, '"panel": LP["panel"]}', '"panel": LP["panel"], "block": {k: x for k, x in LS["block"].items() if k != "stays"}}'),
    (LV, '"panel": LP["panel"]}', '"panel": LP["panel"], "seal_beside_ends": False}'),
    (LV, "return {**LS,", "return {**{k: x for k, x in LS.items() if k != 'block'},"),
    (LV, '"panel": LP["panel"]}', '"panel": LS["panel"]}'),
    (LV, '"panel": LP["panel"]}', '"panel": LP["panel"], "run_change": {"forward_form": "lean16_compiled"}}'),
    (LV, '"kind": "LS-04"', '"kind": "LS-03"'),
    (LV, "[30.0, None])", "[None, 30.0])"),
    (LV, '"chain": {**LP["chain"], **chain}', '"chain": {**LS["chain"], **chain}'),
    (LW, "[None, 30.0]", "[None, 40.0]"), (LW, "links=4", "links=5"), (LW, "days=4", "days=9"), (LW, "readings=[]", 'readings=[{"generations": 480, "least": 19.0}]'),
    (REC, "| `chain.days` | `14` |", "| `chain.days` | `9` |"), (REC, "wants about 145.4", "wants about 143.4"), (REC, "+65 | **+30**", "+65 | **+40**"),
    (REC2, "| `block.stays` | `\"at_seal\"` |\n", ""), (REC2, "to A-2655 |", "to A-2775 |"),
    ("scripts/runs/ls.py", '"chosen_by": "continues"}, "block": STAYS}', '"chosen_by": "continues"}, "block": {**STAYS, "generations": 6}}'),
]


def failed(*tests: str) -> set[str]:
    out = ROOT / "out.xml"
    out.unlink(missing_ok=True)
    subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=short", "--durations=0", "--durations-min=1", f"--junitxml={out}", *tests], cwd=ROOT, check=False)
    cases = list(ET.parse(out).getroot().iter("testcase"))
    print("SECONDS IN ALL", round(sum(float(c.get("time") or 0) for c in cases), 1), "CASES", len(cases))
    return {str(c.get("name")) for c in cases if c.find("failure") is not None or c.find("error") is not None}


def plant(file: str, there: str, instead: str) -> str:
    text = (ROOT / file).read_text()
    assert text.count(there) == 1, (file, there, text.count(there))
    (ROOT / file).write_text(text.replace(there, instead))
    return text


if sys.argv[1] == "record-faults":
    tests = ("tests/test_long_line_after_ls_record.py", "tests/test_run_table_record.py", "tests/test_long_line_job_stays_record.py")
    missed = [] if not failed(*tests) else ["they fail without a fault"]
    for fault in RECORDS:
        old = plant(*fault)
        seen = failed(*tests)
        (ROOT / fault[0]).write_text(old)
        print("FAULT", fault[1:], "SEEN BY", sorted(seen))
        missed += [] if seen else [str(fault)]
    print("FAULTS", len(RECORDS), "MISSED", missed)
    raise SystemExit(bool(missed))
fault, wanted = WALKS[sys.argv[1]]
if fault is not None:
    plant(*fault)
bad = failed("tests/test_run_way_back.py")
print("FAILED", sorted(bad), "WANTED", sorted(wanted))
raise SystemExit(bad != wanted)
