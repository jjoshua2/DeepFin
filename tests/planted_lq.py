"""Faults planted one at a time; the test named beside each must fail. This branch only.

    python -u tests/planted_lq.py walk|tables
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WALK = "tests/test_run_older_net.py::test_a_line_takes_the_set_at_a_change_of_link_goes_on_with_it_and_goes_back"
COPY = "tests/test_vm.py::test_how_the_players_of_the_boundary_ended_is_part_of_the_copy"
STRAY = "tests/test_vm.py::test_parent_extra_file_at_the_boundary_is_refused"
R = "tests/test_long_line_whole_set_record.py"
SET, ENDS, READING, BACK, TIMES, WORD, BLOCK = (f"{R}::{x}" for x in (
    "test_lq_is_lo_with_the_set_and_nothing_else", "test_its_links_end_where_los_do", "test_the_reading_at_1455_is_los_and_due_after_the_first_link",
    "test_the_way_back_is_a_table_that_the_code_takes", "test_the_expected_times_follow_from_the_test", "test_the_verdict_of_the_test_is_the_one_that_leads_here", "test_which_net_plays"))
REGISTERED = "tests/test_run_table_record.py"
CHECKS, LQ, CHAIN = "scripts/run_checks.py", "scripts/runs/lq.py", "scripts/run_chain.py"
RECORD, TEST = "docs/experiments/2026-12-27-rl-long-line-whole-set.md", "docs/experiments/2026-12-26-beside-play-whole-set.md"
NET = "return max(g - (2 if run_block.older_net(start) else 1), vn_checks.fork(start, line))"

# name, file, what stands there, what stands there with the fault, the tests that must fail (each of them)
FAULTS: dict[str, list[tuple[str, str, str, str, list[str]]]] = {
    "back": [
        ("a line without a block is played by the older net", "scripts/run_block.py", 'return bool((start.get("block") or {}).get("older_net"))', 'return bool((start.get("block") or {"older_net": True}).get("older_net"))', [WALK]),
    ],
    "walk": [
        ("a link's second generation is played by its own first net", CHECKS, NET, "return max(g - (2 if run_block.older_net(start) and g > vn_checks.fork(start, line) + 2 else 1), vn_checks.fork(start, line))", [WALK]),
        ("the set is not switched on", CHECKS, NET, "return max(g - 1, vn_checks.fork(start, line))", [WALK]),
        ("a link refuses a parent that was sealed beside its players' ends", "scripts/vm_checks.py", "if os.path.lexists(last / \"collect\" / PLAYERS_ENDED):", "if False:", [WALK, COPY]),
        ("a file that nobody knows passes", "scripts/vm_checks.py", "    check(found - {p for p in items", "    check(True or found - {p for p in items", [STRAY, WALK]),
        ("every report beside a collect is known", "scripts/vm_checks.py", "    if os.path.lexists(last / \"collect\" / PLAYERS_ENDED):\n        add(last / \"collect\" / PLAYERS_ENDED)", "    for q in files(last / \"collect\"):\n        if q.suffix == \".json\":\n            add(q)", [STRAY, WALK]),
        ("how they ended is copied of every generation", "scripts/vm_checks.py", "    last = src / f\"gen_{b:04d}\"\n    add(last", "    for g in range(1, b):\n        if os.path.lexists(src / f\"gen_{g:04d}/collect\" / PLAYERS_ENDED):\n            add(src / f\"gen_{g:04d}/collect\" / PLAYERS_ENDED)\n    last = src / f\"gen_{b:04d}\"\n    add(last", [COPY]),
        ("the packer keeps the averaged nets of the last two generations only", "scripts/run_pack.py", "NETS_KEPT = 16", "NETS_KEPT = 2", [WALK]),
    ],
    "tables": [
        ("blocks of eleven", LQ, '"generations": 12', '"generations": 11', [SET, REGISTERED]),
        ("the trainer does not come first", LQ, ', "trainer_first": True', "", [SET, BLOCK, REGISTERED]),
        ("the helpers stay", LQ, '"forward_helpers": False', '"forward_helpers": True', [SET, REGISTERED]),
        ("no seal beside the ends", LQ, '    "seal_beside_ends": True,\n', "", [SET, REGISTERED]),
        ("six links", LQ, "LINKS = 7", "LINKS = 8", [ENDS, REGISTERED]),
        ("another parent", LQ, '"kind": "LO-04"', '"kind": "LO-03"', [SET, REGISTERED]),
        ("a reading late by a link", CHAIN, "if generation(chain) - since >= t.chain.readings[len(done)][\"generations\"] else None", "if generation(chain) - since > t.chain.readings[len(done)][\"generations\"] else None", [READING]),
        ("another expected time", RECORD, "**about 218**", "**about 210**", [TIMES]),
        ("a wrong ratio of a pair", TEST, "| 1.183 | 3.6 |", "| 1.193 | 3.6 |", [WORD]),
        ("another name for the way back", RECORD, "than `LQ`, so `LR`.", "than `LO`, so `LP`.", [BACK]),
    ],
}


def plays(test: str) -> tuple[int, str]:
    """pytest's exit code: 0 all passed, 1 a test failed, and anything else is no answer (5: no such test ran)."""
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-m", "", test], cwd=ROOT, capture_output=True, text=True, check=False)
    return r.returncode, r.stdout[-1500:] + r.stderr[-500:]


def main() -> int:
    chosen, bad = FAULTS[sys.argv[1]], []
    for test in sorted({t for *_, tests in chosen for t in tests}):
        code, said = plays(test)
        print(f"without a fault: {'passes' if code == 0 else f'NO PASS ({code})'}  {test}", flush=True)
        if code != 0:
            print(said)
            return 2
    for name, file, there, fault, tests in chosen:
        path, begun = ROOT / file, time.monotonic()
        text = path.read_text()
        if text.count(there) != 1:
            print(f"NOT PLANTED ({text.count(there)} places): {name}")
            bad.append(name)
            continue
        path.write_text(text.replace(there, fault))
        try:
            for test in tests:
                code, said = plays(test)
                failed = code == 1
                last = next((x for x in reversed(said.splitlines()) if x.startswith(("FAILED", "ERROR"))), "")[:230]
                print(f"{'seen' if failed else 'NOT SEEN'}: {name}: {test.rpartition('::')[2]} ({time.monotonic() - begun:.0f} s) {last}", flush=True)
                if not failed:
                    bad.append(f"{name}: {test}")
                    print(said)
        finally:
            path.write_text(text)
    print(f"{len(chosen)} faults, not seen or not planted: {bad}")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
