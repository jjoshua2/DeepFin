"""Faults planted one at a time in the look between two generations and in a block's end; every test named beside one must fail. This branch only.

    python -u tests/planted_look.py            (``plants``: only whether each finds its place)
"""
from __future__ import annotations

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATE, BLOCK, CONTROL, CONDUCTOR = "chess_anti_engine/utils/gpu_gate.py", "scripts/run_block.py", "scripts/run_control.py", "scripts/rl_run_block.py"
CALLS, LETS, HIDES = "test_what_only_calls_itself_a_query_is_a_holder_like_any_other", "test_the_look_between_two_children_lets_a_query_be_and_the_full_check_does_not", "test_a_query_hides_no_job"
REAL, FOREIGN, AGAIN = "test_a_query_of_somebody_else_ends_no_block_and_begins_none", "test_a_foreign_job_between_two_generations_ends_the_block", "test_a_launch_looks_at_the_card_again_between_its_children"
WAITS, TIME, SAID, NAMES = ("test_a_block_waits_for_players_that_stand_in_the_driver_and_nobody_else_does", "test_whatever_ends_a_block_gives_the_driver_its_time",
                            "test_the_reason_is_said_before_anything_is_ended", "test_the_log_names_a_query_that_was_let_be")
STAYS, BETWEEN, BESIDE = "test_a_conductor_that_fails_says_why_before_it_ends_its_job", "test_a_conductor_that_fails_between_two_jobs_says_why", "test_a_conductor_that_fails_beside_a_job_says_why"
SAYS = "    except Exception as exc:\n        says_failed(exc)\n        raise\n"
KEPT, NOW = "    finally:\n        if kept is not None:\n            kept.ends()\n", "    finally:\n        for x in (now, after):\n"
QUERY = "    return (os.path.basename(name) == QUERY_PROGRAM and stat.S_ISREG(file.st_mode) and file.st_uid == 0 and not file.st_mode & (stat.S_IWGRP | stat.S_IWOTH)\n"
# name, file, what stands there, what stands there with the fault, tests that must fail
FAULTS = [
    ("every holder is let be", GATE, "if queries is not None and card_query(pdir, argv, seams.fd_stat):", "if queries is not None:", [CALLS, FOREIGN, AGAIN]),
    ("a query by the name in its command line", GATE, "os.path.basename(name) == QUERY_PROGRAM", "os.path.basename(argv[0]) == QUERY_PROGRAM", [CALLS]),
    ("whoever the file belongs to", GATE, "and file.st_uid == 0 and", "and", [CALLS]),
    ("whoever may write the file", GATE, " and not file.st_mode & (stat.S_IWGRP | stat.S_IWOTH)", "", [CALLS]),
    ("whatever it is asked for", GATE, "            and all(_QUERY_ARGUMENT.fullmatch(a) for a in argv[1:]))", "            and True)", [CALLS]),
    ("one that cannot be read is a query", GATE, "    except OSError:\n        return False\n    return (os.path", "    except OSError:\n        return True\n    return (os.path", [CALLS]),
    ("the look refuses a query as before", GATE, "queries=[] if queries is None else queries)[0]", "queries=None)[0]", [LETS, REAL]),
    ("the full check lets a query be", GATE, "    r, s, scan_notes = probe_processes(seams, self_pid, uid, sharing, home, foreign)", "    r, s, scan_notes = probe_processes(seams, self_pid, uid, sharing, home, foreign, [])", [LETS]),
    ("the scan ends at a query", GATE, "                    queries.append(f\"pid {p}: {one_line(shown)}\")\n                    break\n",
     "                    queries.append(f\"pid {p}: {one_line(shown)}\")\n                    return None, \"\", notes\n", [HIDES, REAL]),
    ("the log does not name it", CONDUCTOR, "**({\"queries\": queries} if queries else {})", "**{}", [NAMES, REAL]),
    ("a block has the time of any other group", BLOCK, "ENDING_S, SLOW_END_S = 240.0, 15.0", "ENDING_S, SLOW_END_S = 5.0, 15.0", [WAITS]),
    ("the end of a block has it not", BLOCK, "            ends(self.process)\n", "            stop_child_group(self.process)\n", [TIME]),
    ("the stop of a job has it not", CONTROL, "            run_block.ends(child)\n", "            super().puts_away(child)\n", [TIME]),
    ("the reason comes after the end", CONTROL, "            if not refused:\n                print(", "            block.end()\n            if not refused:\n                print(", [SAID]),
    ("a conductor whose job stays fails without a word", CONDUCTOR, SAYS + KEPT, KEPT, [STAYS]),
    ("any other conductor does", CONDUCTOR, SAYS + NOW, NOW, [BETWEEN, BESIDE]),
    ("it says so after it has ended its job", CONDUCTOR, SAYS + KEPT, SAYS.replace("        says", "        if kept is not None:\n            kept.ends()\n        says") + KEPT, [STAYS]),
    ("a failure beside a job has no reason", CONDUCTOR, "says(over=why, why=why)", "says(over=why)", [BESIDE]),
    ("it writes into the log that is final", CONDUCTOR, "            writes_to(os.devnull)  # the log is final\n            says(code=code, goes_on=goes_on)\n", "            says(code=code, goes_on=goes_on)\n", [BETWEEN]),
]
FILES = ["tests/test_gpu_gate.py", "tests/test_child_group.py", "tests/test_run_block.py", "tests/test_run_stays.py"]
del QUERY
bad = []
for name, file, there, instead, wanted in FAULTS:
    path = ROOT / file
    text = path.read_text()
    assert text.count(there) == 1, (name, text.count(there))
    if sys.argv[1:] == ["plants"]:
        continue
    path.write_text(text.replace(there, instead))
    try:
        subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=no", "--junitxml=out.xml", *FILES, "-k", " or ".join(sorted({x for *_, w in FAULTS for x in w}))],
                       cwd=ROOT, check=False, stdout=subprocess.DEVNULL, timeout=900)
        failed = {str(c.get("name")).partition("[")[0] for c in ET.parse(ROOT / "out.xml").getroot().iter("testcase") if c.find("failure") is not None or c.find("error") is not None}
    finally:
        path.write_text(text)
    missed = sorted(set(wanted) - failed)
    bad += [name] * bool(missed)
    print("SEEN  " if not missed else "MISSED", name, "| failed:", sorted(failed), "| missed:" if missed else "", missed or "")
print(len(FAULTS), "faults,", len(bad), "missed", bad)
raise SystemExit(bool(bad))
