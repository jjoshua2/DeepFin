"""Plants one fault after another in the gate; the new tests must fail for each, and pass without any."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

GATE, TESTS = Path("chess_anti_engine/utils/gpu_gate.py"), "tests/test_gpu_gate_processes_first.py"
FIRST = "    if rdevs and reason is None and not test_mode and probe_processes(seams, self_pid, uid, sharing, home)[0]:\n"
WAIT = "        seams.sleep(UTIL_SAMPLES - 1.0)\n"
SECOND = "        why, _, scan_notes = probe_processes(seams, self_pid, uid, sharing, home)\n"
LAST = "    r, s, scan_notes = probe_processes(seams, self_pid, uid, sharing, home, foreign)\n"
STILL = '    why, seen = probe_memory(seams.nvidia_smi or _run_smi, home, own_mib) if asks else (None, "")\n'
FAULTS = {
    "the card first, as on main": [(FIRST, "    if False:\n")],
    "no second look": [(WAIT + SECOND, SECOND)],
    "a shorter wait": [(WAIT, "        seams.sleep(1.0)\n")],
    "the look before the wait decides": [(WAIT + SECOND, SECOND + WAIT)],
    "no look after the card's answers": [(LAST, '    r, s, scan_notes = None, "", []\n')],
    "no question without a device file": [(FIRST, FIRST.replace("rdevs and ", ""))],
    "the override is not told what the card says": [(FIRST, FIRST.replace("reason is None and ", ""))],
    "the test seam loses the old order": [(FIRST, FIRST.replace("not test_mode and ", ""))],
    "a foreign job refuses in the first look": [(FIRST, FIRST.replace("sharing, home", "None, home")), (SECOND, SECOND.replace("sharing, home", "None, home"))],
    "the notes of the scan are lost": [("reasons=[why], notes=[*notes, *scan_notes])", "reasons=[why], notes=notes)")],
    "the notes before the scan are lost": [("reasons=[why], notes=[*notes, *scan_notes])", "reasons=[why], notes=scan_notes)")],
    "a refusal without its reason": [("reasons=[why], notes=[*notes", "reasons=[], notes=[*notes")],
    "a refusal that passes": [('return GateDecision(EXIT_REFUSED, "REFUSED", reasons=[why], notes=[*notes, *scan_notes])', 'return GateDecision(EXIT_OK, "OK", reasons=[why], notes=[*notes, *scan_notes])')],
    "the look between two generations takes the new order": [(STILL, "    if probe_processes(seams, seams.pid or 0, seams.uid or 0)[0]:\n        asks = False\n" + STILL)],
}


def passes() -> bool:
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", TESTS], capture_output=True, text=True, check=False)
    print("   ", *[x for x in run.stdout.splitlines() if x.startswith("FAILED") or " passed" in x or " failed" in x][:2], sep="\n    ")
    return run.returncode == 0


clean, missed = GATE.read_text(), []
try:
    for name, changes in FAULTS.items():
        text = clean
        for old, new in changes:
            assert text.count(old) == 1, (name, text.count(old), old)
            text = text.replace(old, new)
        GATE.write_text(text)
        print(name, flush=True)
        if passes():
            missed.append(name)
finally:
    GATE.write_text(clean)
print("without a fault", flush=True)
assert passes(), "the tests fail without a fault"
print(f"{len(FAULTS) - len(missed)} of {len(FAULTS)} faults found; missed: {missed}")
sys.exit(bool(missed))
