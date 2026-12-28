"""This branch only: a reviewer's faults, planted one at a time. Prints for each whether the named tests see it; ``open``: nobody has to, the answer is the finding."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BITS, FAST, HOLDS = "tests/test_job_stays.py::test_one_job_makes_the_bits_that_a_job_for_each_generation_makes[at_seal]", "tests/test_run_stays.py", "tests/test_trainer_holds.py"
JOB, CONDUCTOR, CHECKS, PHASE, LEARN = "scripts/rl_run_phase.py", "scripts/rl_run_block.py", "scripts/run_checks.py", "scripts/rl_vn_phase.py", "chess_anti_engine/simple_rl/learn.py"
TOLD = "tests/test_job_stays.py::test_a_loss_between_the_turn_and_the_gate_is_a_pause"
OLDER = "tests/test_run_older_net.py::test_the_claim_refuses_games_that_could_not_begin_early"
OTHER = "tests/test_job_stays.py::test_players_that_were_told_another_plan_are_not_gone_on_with"
GATE = '            gate(run, "--own-gpu" not in sys.argv, again=True)  # before the players\' moves: a log with moves and without this is a loss that no resume takes\n'
WORDS = "            words.passes_on(whole=False)\n"
MARK = '            (run / line / f"loop/gen_{g:04d}" / run_block.EARLY).unlink()  # from here on it is the folder of a job at its turn\n'
FAULTS = {
    "c": [
        ("the words come before the gate", JOB, GATE + WORDS, WORDS + GATE, [TOLD]),
        ("the conductor quotes nothing", CONDUCTOR, "            out = quoted(out)\n", "            pass\n", [FAST, TOLD]),
        ("the mark goes before the gate", JOB, GATE + WORDS, MARK.replace(".unlink()", ".unlink(missing_ok=True)") + GATE + WORDS, [TOLD]),
        ("a file error costs the generation that learns", JOB, "except (OSError, RuntimeError, ValueError) as exc", "except RuntimeError as exc", [FAST]),
        ("a pass beside a foreign job lets players go on", CONDUCTOR, 'job["next"] if made + 1 < start["block"]["generations"] and status == "OK" else None)', 'job["next"] if made + 1 < start["block"]["generations"] else None)', [FAST]),
        ("the players' memory is asked for twice", CHECKS, "(0 if there else k * PLAYER_HOST_GIB)", "k * PLAYER_HOST_GIB", [OLDER]),
        ("the generation is not drawn anew at its turn", JOB, 'why = _becomes(after["argv"], g) or _goes_on_with(checks.phase(run, line, g), crew)', 'why = _becomes(after["argv"], g)', [OTHER]),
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
