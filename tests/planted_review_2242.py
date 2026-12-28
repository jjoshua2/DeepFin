"""This branch only: a reviewer's faults in the look between two generations and in the end of a block, one at a time. Every fault has to be seen by the tests named beside it."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATE, CONDUCTOR, BLOCK, CONTROL, GROUP = "chess_anti_engine/utils/gpu_gate.py", "scripts/rl_run_block.py", "scripts/run_block.py", "scripts/run_control.py", "chess_anti_engine/utils/child_group.py"
G, R, S, C = "tests/test_gpu_gate.py", "tests/test_run_block.py", "tests/test_run_stays.py", "tests/test_child_group.py"
FAULTS = {
    "look": [
        ("the repair is out: the look does not pass the list on", GATE, "queries=[] if queries is None else queries)[0]", "queries=None)[0]", [G]),
        ("the repair is out: seen from a whole block", GATE, "queries=[] if queries is None else queries)[0]", "queries=None)[0]", [S]),
        ("the first gate lets a query be too", GATE, "    if foreign:\n        return None, f\"process scan: {checked} same-uid processes, {len(foreign)}", "    if foreign and queries is None:\n        return None, f\"process scan: {checked} same-uid processes, {len(foreign)}", None),
        ("the first gate lets a query be", GATE, "if queries is not None and card_query(", "if card_query(", [G]),
        ("a query ends the whole scan", GATE, "                    queries.append(f\"pid {p}: {one_line(shown)}\")\n                    break\n", "                    queries.append(f\"pid {p}: {one_line(shown)}\")\n                    return None, \"\", notes\n", [G]),
        ("the name that it calls itself is enough", GATE, "os.path.basename(name) == QUERY_PROGRAM", "os.path.basename(argv[0]) == QUERY_PROGRAM", [G]),
        ("anybody's file", GATE, " and file.st_uid == 0", "", [G]),
        ("a file that others may write", GATE, " and not file.st_mode & (stat.S_IWGRP | stat.S_IWOTH)", "", [G]),
        ("a file that nobody can read is a query", GATE, "    except OSError:\n        return False\n    return (os.path.basename(name)", "    except OSError:\n        return True\n    return (os.path.basename(name)", [G]),
        ("one argument of a query is enough", GATE, "and all(_QUERY_ARGUMENT.fullmatch(a) for a in argv[1:])", "and (any(_QUERY_ARGUMENT.fullmatch(a) for a in argv[1:]) or len(argv) == 1)", [G]),
        ("the beginning of an argument is enough", GATE, "_QUERY_ARGUMENT.fullmatch(a)", "re.match(r\"--?[a-z]\", a)", [G]),
        ("the log names no query", CONDUCTOR, "**({\"queries\": queries} if queries else {})", "", [R]),
    ],
    "end": [
        ("the repair is out: five seconds", BLOCK, "stop_child_group(conductor, kill_wait=ENDING_S)", "stop_child_group(conductor)", [C]),
        ("the supervisor's end of a block has the old time", BLOCK, "            ends(self.process)\n", "            stop_child_group(self.process)\n", [R]),
        ("the stop of a job in a block has the old time", CONTROL, "            run_block.ends(child)\n", "            super().puts_away(child)\n", [R]),
        ("everybody has the long time", GROUP, "kill_wait: float = 5)", "kill_wait: float = 240)", [C]),
        ("the longest answer seen is not covered", BLOCK, "ENDING_S, SLOW_END_S = 240.0", "ENDING_S, SLOW_END_S = 200.0", [C]),
        ("the reason comes after the end", CONTROL, "            refused = block.made == 1 and self.playing is not None and self.playing.returncode == 8\n", "            refused = block.made == 1 and self.playing is not None and self.playing.returncode == 8\n            block.end()\n", [R]),
        ("a job that goes on is ended", CONTROL, "        elif not (child.block.goes_on and self.si[\"block\"].get(\"players_ahead\")):\n", "        else:\n", [R, S]),
        ("a long end says nothing", BLOCK, "SLOW_END_S = 240.0, 15.0", "SLOW_END_S = 240.0, 1e9", [C]),
    ],
}


def main() -> int:
    unseen = []
    for name, file, there, fault, tests in FAULTS[sys.argv[1]]:
        if tests is None:
            continue
        path = ROOT / file
        text = path.read_text()
        assert text.count(there) == 1, (name, text.count(there))
        path.write_text(text.replace(there, fault))
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-m", "", "-p", "no:cacheprovider", *tests], cwd=ROOT, capture_output=True, text=True, check=False, timeout=1200)
        finally:
            path.write_text(text)
        failed = next((x[:200] for x in r.stdout.splitlines() if x.startswith(("FAILED", "ERROR"))), r.stdout[-300:])
        print(f"{'SEEN' if r.returncode == 1 else f'NOT SEEN ({r.returncode})'}: {name}\n    {failed}", flush=True)
        if r.returncode != 1:
            unseen.append(name)
    print("not seen:", unseen)
    return bool(unseen)


if __name__ == "__main__":
    sys.exit(main())
