"""Review: faults that the author did not plant. Each is run against the new test file, and one that lives there against the older gate tests too."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

GATE = Path("chess_anti_engine/utils/gpu_gate.py")
NEW = ["tests/test_gpu_gate_processes_first.py"]
OLDER = ["tests/test_gpu_gate.py", "tests/test_gpu_gate_sharing.py", "tests/test_gpu_gate_zombie.py", "tests/test_gpu_gate_review2.py"]
FIRST = "    if rdevs and reason is None and not test_mode and probe_processes(seams, self_pid, uid, sharing, home)[0]:\n"
WAIT = "        seams.sleep(UTIL_SAMPLES - 1.0)\n"
SECOND = "        why, _, scan_notes = probe_processes(seams, self_pid, uid, sharing, home)\n"
REFUSES = '            return GateDecision(EXIT_REFUSED, "REFUSED", reasons=[why], notes=[*notes, *scan_notes])\n'
LAST = "    r, s, scan_notes = probe_processes(seams, self_pid, uid, sharing, home, foreign)\n"
RETURNS = "    return GateDecision(EXIT_REFUSED, \"REFUSED\", reasons=reasons, notes=notes)\n"
FAULTS = {
    "nothing changed": [],
    "after a clean second look the last look is left out": [
        (FIRST, "    clean = False\n" + FIRST), (REFUSES, REFUSES + "        clean = True\n"),
        (LAST, '    r, s, scan_notes = (None, "process scan: clean", []) if clean else probe_processes(seams, self_pid, uid, sharing, home, foreign)\n')],
    "a longer wait": [(WAIT, "        seams.sleep(UTIL_SAMPLES + 1.0)\n")],
    "only the flag counts as the override": [(FIRST, FIRST.replace("reason is None", "allow_reason is None"))],
    "a refusal with the code of a usage error": [(REFUSES, REFUSES.replace("EXIT_REFUSED", "EXIT_USAGE"))],
    "the second look's notes are added to a pass": [(REFUSES, REFUSES + "        notes += scan_notes\n")],
    "the first look comes before the owner's file is read": [
        (FIRST, FIRST.replace("sharing, home", "None, home")), (SECOND, SECOND.replace("sharing, home", "None, home"))],
    "a refusal after the answers names the process alone": [(RETURNS, RETURNS.replace("reasons=reasons", "reasons=reasons[-1:]"))],
    "the first look alone refuses for a listed job": [(WAIT, '        if "GPU work is running" in str(probe_processes(seams, self_pid, uid, sharing, home)[0]):\n'
                                                       '            return GateDecision(EXIT_REFUSED, "REFUSED", reasons=["GPU work is running"], notes=notes)\n' + WAIT)],
    "a wait and a second look also when nobody refuses": [(FIRST, FIRST.replace(", home)[0]:", ", home) is not None:"))],
}


def run(files: list[str]) -> str:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rf", "--tb=no", "-p", "no:cacheprovider", *files], capture_output=True, text=True, check=False)
    failed = sorted({x.split("::")[1].split("[")[0].split(" ")[0] for x in r.stdout.splitlines() if x.startswith("FAILED ")})
    return f"exit {r.returncode}, failed: {failed}"


clean = GATE.read_text()
try:
    for name, changes in FAULTS.items():
        text = clean
        for old, new in changes:
            assert text.count(old) == 1, (name, text.count(old), old)
            text = text.replace(old, new)
        GATE.write_text(text)
        said = run(NEW)
        print(f"{name}: new file: {said}", flush=True)
        if said.startswith("exit 0"):
            print(f"    older gate tests: {run(OLDER)}", flush=True)
finally:
    GATE.write_text(clean)
