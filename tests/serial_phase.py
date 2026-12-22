"""Which test files run in the validator's one-process phase.

tests/conftest.py marks their tests ``serial``; scripts/validate.py selects
the phases by that marker. Standard library only.
"""

from __future__ import annotations

import os
import re

# Which files run in the validator's one-process phase instead of under xdist.
#
# A file that starts processes, installs or sends signals, or asserts on the set
# of live threads depends on state that belongs to the whole process and on the
# host not being saturated. Under xdist such files failed in a different place
# on every run: a neighbour's leftover thread or SIGINT handler, or a kill
# timeout missed on a loaded runner. The rule is read off the source so a new
# file of that kind is covered without anyone remembering a list.
_SERIAL_SOURCE = re.compile(
    r"\bsubprocess\b|\bsignal\.|\bmultiprocessing\b|ProcessPoolExecutor|os\.fork\("
    r"|threading\.enumerate\(|threading\.active_count\("
    # A real Stockfish started through production code rather than in the test.
    r"|StockfishUCI|stockfish_binary|find_stockfish"
    # Wall-clock dependence: short timeouts, measured durations, sleeps and
    # threads raced against a deadline all assume an unloaded host.
    r"|timeout(_s|_seconds)?\s*=\s*0?\.\d|time\.(monotonic|perf_counter|time|sleep)\("
    r"|threading\.Thread\(|ThreadPoolExecutor|elapsed\s*[<>]"
)
# CPU-bound files that only run a program to its end and check what it wrote. For them the word `subprocess` alone is no
# reason to run in one process. Any other match of the rule above still is, and so is a match of _HURRIES_A_PROGRAM:
# a program that is not simply waited for, or a timeout below a minute. Like the rule, this reads the text only: a
# timeout in a variable, or a program started by an imported helper, is not seen.
_HURRIES_A_PROGRAM = re.compile(
    r"\bPopen\b|\.(kill|terminate|send_signal)\(|timeout(_s|_seconds)?\s*=\s*[0-5]?\d(\.\d*)?(?![\d._])"
)
RUNS_PROGRAMS_TO_THE_END = frozenset({
    "test_change_scoped_script_tests.py",
    "test_era_forgetting_probe.py",
    "test_packaging_extras.py",
    "test_position_api.py",
    "test_repair_corpus_history.py",
    "test_simple_rl_collect_damage.py",
    "test_simple_rl_collect_damage_records.py",
    "test_simple_rl_retarget.py",
})
# Load-sensitive files the rule does not reach: they race threads against
# wall-clock deadlines without touching processes or signals.
SERIAL_TEST_FILES = frozenset({
    "test_cross_unit_teacher_generation.py",
    "test_lc0_control_drivers.py",
    "test_selfplay_label_overlap.py",
    "test_server_lease_assign_lock_multiwaiter.py",
})
_serial_by_path: dict[str, bool] = {}


def runs_in_serial_phase(path: os.PathLike[str]) -> bool:
    key = os.fspath(path)
    if key not in _serial_by_path:
        name = os.path.basename(key)
        with open(key, encoding="utf-8") as handle:
            source = handle.read()
        serial = name in SERIAL_TEST_FILES
        if name in RUNS_PROGRAMS_TO_THE_END:
            serial = serial or bool(_HURRIES_A_PROGRAM.search(source))
            source = re.sub(r"\bsubprocess\b", "", source)
        _serial_by_path[key] = serial or bool(_SERIAL_SOURCE.search(source))
    return _serial_by_path[key]
