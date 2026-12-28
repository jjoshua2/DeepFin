"""This branch only: a reviewer's faults, planted one at a time. Prints for each whether the named tests see it; ``open``: nobody has to, the answer is the finding."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BITS, FAST, HOLDS = "tests/test_job_stays.py::test_one_job_makes_the_bits_that_a_job_for_each_generation_makes[at_seal]", "tests/test_run_stays.py", "tests/test_trainer_holds.py"
PLAN = "tests/test_review_2238.py::test_players_that_were_told_another_plan_are_not_gone_on_with"
JOB, CONDUCTOR, CHECKS, PHASE, LEARN = "scripts/rl_run_phase.py", "scripts/rl_run_block.py", "scripts/run_checks.py", "scripts/rl_vn_phase.py", "chess_anti_engine/simple_rl/learn.py"
FAULTS = {
    "a": [
        ("the next play has the net of the one before", JOB, "phase.line, phase.g + 1)[\"path\"])", "phase.line, phase.g)[\"path\"])", [BITS]),
        ("torch is seeded once in a process", LEARN, "    torch.manual_seed(global_seed)\n", "    if not getattr(torch, '_seeded', False):\n        torch.manual_seed(global_seed)\n        torch._seeded = True\n", [BITS]),
        ("numpy is seeded once in a process", LEARN, "    np.random.seed(global_seed)\n", "    if not getattr(np, '_seeded', False):\n        np.random.seed(global_seed)\n        np._seeded = True\n", [BITS]),
        ("every learn step takes its memory anew", PHASE, "(HeldMemory() if block is None else block.holds)", "HeldMemory()", [BITS]),
    ],
    "b": [
        ("a pass beside a foreign job lets players go on", CONDUCTOR, "job[\"next\"] if made + 1 < start[\"block\"][\"generations\"] and status == \"OK\" else None)\n            code, waits", "job[\"next\"] if made + 1 < start[\"block\"][\"generations\"] else None)\n            code, waits", [FAST]),
        ("the players' memory is asked for twice", CHECKS, "(0 if there else k * PLAYER_HOST_GIB)", "k * PLAYER_HOST_GIB", [FAST, HOLDS]),
        ("the generation is not drawn anew at its turn", JOB, "why = _becomes(after[\"argv\"], g) or _goes_on_with(checks.phase(run, line, g), crew)", "why = _becomes(after[\"argv\"], g)", [BITS, PLAN]),
    ],
}


def runs(test: str) -> tuple[int, str]:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", test], cwd=ROOT, capture_output=True, text=True, check=False, timeout=900)
    return r.returncode, r.stdout


def main() -> int:
    for name, file, there, fault, tests in FAULTS[sys.argv[1]]:
        path = ROOT / file
        text = path.read_text()
        assert text.count(there) == 1, (name, text.count(there))
        path.write_text(text.replace(there, fault))
        try:
            for test in tests:
                code, said = runs(test)
                errors = [x[:300] for x in said.splitlines() if x.startswith(("E  ", "FAILED", "ERROR"))][:6]
                print(f"{'SEEN' if code == 1 else 'NOT SEEN' if code == 0 else f'CODE {code}'}: {name}: {test.rpartition('/')[2]}\n    " + "\n    ".join(errors), flush=True)
        finally:
            path.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
