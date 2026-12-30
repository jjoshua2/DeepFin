"""Faults planted in the look for other processes (gpu_gate.py); the tests must see each. This branch only."""
from __future__ import annotations

import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG, LIMIT_S = ROOT / "out.log", 150
GATE = ROOT / "chess_anti_engine/utils/gpu_gate.py"
TESTS = ("tests/test_gpu_gate_zombie.py", "tests/test_gpu_gate.py", "tests/test_gpu_gate_sharing.py", "tests/test_gpu_gate_review2.py")
FAULTS = [
    ("no wait at all", "        if queries is None or not isinstance(exc, PermissionError) or int(pdir.name) in waited:\n            return False\n", "        if True:\n            return False\n"),
    ("the full check waits too", "if queries is None or not isinstance(exc, PermissionError)", "if not isinstance(exc, PermissionError)"),
    ("it waits again and again", " or int(pdir.name) in waited:\n", ":\n"),
    ("every unreadable one is let be", "        return now is not None\n", "        return True\n"),
    ("one that is ending refuses", '        return "ending"\n', "        return None\n"),
    ("one that is ending is not named", '        elif now == "ending":\n', '        elif now == "never":\n'),
    ("one that became readable is not looked at again", "            todo.append(int(pdir.name))  # judged once more, from its command line on\n", "            pass\n"),
    ("a zombie is waited for", "        if not pdir.exists() or _is_zombie(pdir):\n            return \"gone\"\n        try:\n            list(", "        if not pdir.exists():\n            return \"gone\"\n        try:\n            list("),
    ("one that is gone after the last look refuses", '    return None if pdir.exists() else "gone"  #', "    return None  #"),
    ("one ending thread is enough", "return bool(tasks) and all(ending(t) for t in tasks)", "return bool(tasks) and any(ending(t) for t in tasks)"),
    ("no task is an end", "return bool(tasks) and all(ending(t) for t in tasks)", "return all(ending(t) for t in tasks)"),
    ("only the flag counts", "return fields[0] in _DEAD_STATES or bool(int(fields[6]) & _PF_EXITING)", "return bool(int(fields[6]) & _PF_EXITING)"),
    ("only the state counts", "return fields[0] in _DEAD_STATES or bool(int(fields[6]) & _PF_EXITING)", "return fields[0] in _DEAD_STATES"),
    ("another flag", "_PF_EXITING = 0x4 ", "_PF_EXITING = 0x400000 "),
    ("the field beside it", "int(fields[6]) & _PF_EXITING", "int(fields[5]) & _PF_EXITING"),
    ("the state after the first bracket", '        fields = (task / "stat").read_text().rpartition(")")[2].split()\n', '        fields = (task / "stat").read_text().partition(")")[2].split()\n'),
    ("what cannot be read of a task is an end", "        except (OSError, IndexError, ValueError):\n            return False\n\n    before = look()\n", "        except (OSError, IndexError, ValueError):\n            return True\n\n    before = look()\n"),
    ("one look decides", "    before = look()\n    for _ in range(5):\n", "    return look()\n    before = look()\n    for _ in range(5):\n"),
    ("one yes of two is enough", "        if now == before:\n            return now\n", "        if now or before:\n            return True\n"),
    ("one no of two is enough", "        if now == before:\n            return now\n", "        if not (now and before):\n            return False\n        return True\n"),
    ("looks that never agree are an end", "        before = now\n    return False\n", "        before = now\n    return True\n"),
    ("the wait is longer", "LOOK_AGAIN_S = 3.0", "LOOK_AGAIN_S = 30.0"),
    ("the wait is shorter", "LOOK_AGAIN_S = 3.0", "LOOK_AGAIN_S = 0.3"),
    ("an allowlisted agent is waited for", "            if exe in FD_UNREADABLE_ALLOW:\n                notes.append(f\"pid {p} ({exe}) is allowlisted; its fds were not read\")\n                continue\n            if let_be(pdir, shown, exc):\n                continue\n",
     "            if let_be(pdir, shown, exc):\n                continue\n            if exe in FD_UNREADABLE_ALLOW:\n                notes.append(f\"pid {p} ({exe}) is allowlisted; its fds were not read\")\n                continue\n"),
    ("the scan ends at one that is let be", "            if let_be(pdir, shown, exc):\n                continue\n", "            if let_be(pdir, shown, exc):\n                break\n"),
    ("a single fd is not waited for", "                if let_be(pdir, shown, exc):\n                    break\n", ""),
]


def failed() -> set[str]:
    out = ROOT / "out.xml"
    out.unlink(missing_ok=True)
    began = time.monotonic()
    try:
        subprocess.run([sys.executable, "-u", "-m", "pytest", "-v", "--tb=line", f"--junitxml={out}", *TESTS], cwd=ROOT, check=False, stdout=LOG.open("w"), timeout=LIMIT_S)
    except subprocess.TimeoutExpired:  # subprocess.run has ended it
        return {f"HANGS for {LIMIT_S} s in " + LOG.read_text().splitlines()[-1]}
    print("seconds", round(time.monotonic() - began, 1), flush=True)
    cases = list(ET.parse(out).getroot().iter("testcase"))
    assert len(cases) > 100, len(cases)
    return {str(c.get("name")) for c in cases if c.find("failure") is not None or c.find("error") is not None}


text = GATE.read_text()
assert not (bad := failed()), bad
missed = []
for name, there, instead in FAULTS:
    assert text.count(there) == 1, (name, text.count(there))
    GATE.write_text(text.replace(there, instead))
    seen = failed()
    print("SEEN" if seen else "MISSED", name, sorted(seen), flush=True)
    missed += [] if seen else [name]
GATE.write_text(text)
print("FAULTS", len(FAULTS), "MISSED", missed)
raise SystemExit(bool(missed))
