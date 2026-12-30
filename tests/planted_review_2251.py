"""A reviewer's look at pull request 2251: faults of his own in the new code, one at a time, against the test files of the gate and of a block."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "chess_anti_engine/utils/gpu_gate.py"
FIRST, MORE = ["tests/test_gpu_gate_zombie.py"], ["tests/test_gpu_gate.py", "tests/test_run_block.py"]

WAIT = "    for _ in range(round(LOOK_AGAIN_S / _LOOK_AGAIN_POLL_S)):\n        sleep(_LOOK_AGAIN_POLL_S)\n"
FAULTS: list[tuple[str, str, str]] = [
    ("a readable one is let be and never judged", "            todo.append(int(pdir.name))  # judged once more, from its command line on\n", "            pass\n"),
    ("a living unreadable one goes through", "        return now is not None\n", "        return True\n"),
    ("a living unreadable one counts as gone", 'return None if pdir.exists() else "gone"', 'return "gone"'),
    ("one ending thread is enough", "bool(tasks) and all(ending(t) for t in tasks)", "bool(tasks) and any(ending(t) for t in tasks)"),
    ("no thread at all is an end", "bool(tasks) and all(ending(t) for t in tasks)", "all(ending(t) for t in tasks)"),
    ("the main thread alone is asked", '        tasks = list((pdir / "task").iterdir())\n        return bool(tasks) and', '        tasks = [pdir]\n        return bool(tasks) and'),
    ("another flag", "_PF_EXITING = 0x4 ", "_PF_EXITING = 0x40 "),
    ("the field before", "int(fields[6]) & _PF_EXITING", "int(fields[5]) & _PF_EXITING"),
    ("the field after", "int(fields[6]) & _PF_EXITING", "int(fields[7]) & _PF_EXITING"),
    ("the first bracket", 'fields = (task / "stat").read_text().rpartition(")")[2].split()', 'fields = (task / "stat").read_text().partition(")")[2].split()'),
    ("what cannot be read is an end", "    except (OSError, IndexError, ValueError):\n        return False\n", "    except (OSError, IndexError, ValueError):\n        return True\n"),
    ("a dead thread is no end", "return fields[0] in _DEAD_STATES or bool(int(fields[6]) & _PF_EXITING)", "return bool(int(fields[6]) & _PF_EXITING)"),
    ("the full check waits and lets be too", "if queries is None or not isinstance(exc, PermissionError)", "if not isinstance(exc, PermissionError)"),
    ("one in its end is not named", "            queries.append(f\"pid {pdir.name}: the kernel is ending it, and its fds cannot be read: {one_line(shown)}\")\n", "            pass\n"),
    ("one in its end ends the block", '    if _in_its_end(pdir):\n        return "ending"\n', ""),
    ("a zombie main thread is enough to be gone", "        sleep(_LOOK_AGAIN_POLL_S)\n        if not pdir.exists() or _is_zombie(pdir):", "        sleep(_LOOK_AGAIN_POLL_S)\n        if not pdir.exists() or _proc_state(pdir) in _DEAD_STATES:"),
    ("an unreadable one counts as readable", "        except OSError:\n            continue\n        return \"readable\"\n", "        except OSError:\n            pass\n        return \"readable\"\n"),
    ("no wait at all", WAIT, WAIT.replace("round(LOOK_AGAIN_S / _LOOK_AGAIN_POLL_S)", "0")),
    ("half the wait", WAIT, WAIT.replace("round(", "round(0.5 * ")),
    ("ten times the wait", "LOOK_AGAIN_S = 3.0", "LOOK_AGAIN_S = 30.0"),
    ("the wait is over at the first look", WAIT, WAIT + "        if _in_its_end(pdir):\n            return \"ending\"\n"),
    ("the single fd gets no wait", "                if let_be(pdir, shown, exc):\n                    break\n", ""),
    ("the list of fds gets no wait", "            if let_be(pdir, shown, exc):\n                continue\n", ""),
    ("the scan ends at one that is let be", "            if let_be(pdir, shown, exc):\n                continue\n", "            if let_be(pdir, shown, exc):\n                break\n"),
    ("the caller's list is not used", "queries=[] if queries is None else queries)[0]", "queries=[])[0]"),
    ("a caller without a list gets the old look", "queries=[] if queries is None else queries)[0]", "queries=queries)[0]"),
]


def tests(which: list[str]) -> tuple[int, list[str]]:
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=line", "-p", "no:cacheprovider", *which], cwd=ROOT, capture_output=True, text=True, check=False, timeout=420)
    except subprocess.TimeoutExpired:
        return 99, ["it hangs"]
    lines = r.stdout.splitlines()
    return r.returncode, [x.split("::")[-1][:150] for x in lines if x.startswith(("FAILED", "ERROR"))] or [x for x in lines if " passed" in x]


print("NO FAULT", tests(FIRST), tests(MORE), flush=True)
was = GATE.read_text()
for name, old, new in FAULTS:
    try:
        assert was.count(old) == 1, (name, was.count(old))
        GATE.write_text(was.replace(old, new))
        code, failed = tests(FIRST)
        where = "its own file"
        if code == 0:
            code, failed = tests(MORE)
            where = "the other files"
        print(f"{'SEEN by ' + where if code in (1, 99) else f'NOT SEEN ({code})'}: {name} | {len(failed)}: {failed[:4]}", flush=True)
    finally:
        GATE.write_text(was)
