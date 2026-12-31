"""A reviewer's planted faults for #2260, one at a time, on main with the pull request merged. This branch only."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEARN = ROOT / "chess_anti_engine/simple_rl/learn.py"
MAIN = "a86fb9eed79e3d16ad8ffb16dab71e4ae56a3d65"  # where the pull request begins; main has not changed the file since
T = "tests/test_learner_refusals.py"
SEAL, PROBE = f"{T}::test_the_files_are_on_the_disk_before_the_seal_that_vouches_for_them", f"{T}::test_a_kill_while_the_probe_is_written_leaves_no_probe"
SYNC = "    if resume_files:\n        # The seal vouches for the nets: without this a crash of the machine can keep it and lose them.\n        _make_durable(out_dir, [out_dir])\n"
SEALED = "    for r in snapshot_records:  # sealed: the resume files have no further use\n"
FSYNC = "        np.savez(fh, **arrays)\n        fh.flush()\n        os.fsync(fh.fileno())\n"

# name, (old, new) pairs, tests, whether I expect the tests to see it
FAULTS: list[tuple[str, list[tuple[str, str]], list[str], bool]] = [
    ("the sync comes after the seal", [(SYNC, ""), (SEALED, SYNC + SEALED)], [SEAL], True),
    ("the sync covers another folder", [("_make_durable(out_dir, [out_dir])", "_make_durable(run_dir, [run_dir])")], [SEAL], True),
    ("a weight of 0 counts as on", [("float(self.value_search_weight) > 0, float(self.policy_prior_mix) < 1.0", "float(self.value_search_weight) >= 0, float(self.policy_prior_mix) < 1.0")], [T], True),
    ("a mix of 1 counts as on", [("float(self.policy_prior_mix) < 1.0\n        survivor", "float(self.policy_prior_mix) <= 1.0\n        survivor")], [T], True),
    ("soda is unknown", [('WEIGHT_DECAY_MODES = ("weight_decay", "soda")', 'WEIGHT_DECAY_MODES = ("weight_decay",)')], [T], True),
    ("the line's optimizer_state is unknown", [('OPTIMIZER_STATES = ("fresh", "continue")', 'OPTIMIZER_STATES = ("fresh",)')], [T], True),
    ("aux_weight_decay is left out", [(',\n                                 ("aux_weight_decay", False)):', "):")], [T], True),
    ("the probe's stand-in file is left behind", [("    tmp.replace(path)\n\n\ndef train_generation", "    shutil.copyfile(tmp, path)\n\n\ndef train_generation")], [T], True),
    ("the probe is not synced before its rename", [(FSYNC, "        np.savez(fh, **arrays)\n")], [T], False),
    ("trainer_kwargs no longer checks the temperature", [("    settings.validate_policy_target_temp()\n    floor", "    floor")], [T], False),
]


def plays(test: str) -> tuple[int, str]:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "", test], cwd=ROOT, capture_output=True, text=True, check=False)
    return r.returncode, r.stdout[-6000:] + r.stderr[-500:]


def failed(said: str) -> list[str]:
    return [x.removeprefix("FAILED ").split("::", 1)[-1][:170] for x in said.splitlines() if x.startswith(("FAILED", "ERROR"))]


def main() -> int:
    code, said = plays(T)
    print(f"without a fault: exit {code}", flush=True)
    if code != 0:
        print(said)
        return 2
    text, bad = LEARN.read_text(), []
    old = subprocess.run(["git", "show", f"{MAIN}:chess_anti_engine/simple_rl/learn.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert subprocess.run(["git", "diff", "--quiet", MAIN, "HEAD^1^1", "--", str(LEARN)], cwd=ROOT, check=False).returncode == 0, "main changed learn.py"
    try:
        LEARN.write_text(old)
        code, said = plays(T)
        print(f"main's learner: exit {code}; failed: {len(failed(said))}")
        print("\n".join(f"    {x}" for x in failed(said)), flush=True)
        bad += [] if code == 1 else ["main's learner"]
        for name, edits, tests, seen in FAULTS:
            new = text
            for there, fault in edits:
                if new.count(there) != 1:
                    print(f"NOT PLANTED ({new.count(there)} places): {name}")
                    bad.append(name)
                    break
                new = new.replace(there, fault)
            else:
                LEARN.write_text(new)
                for test in tests:
                    code, said = plays(test)
                    print(f"{'seen' if code == 1 else 'not seen' if code == 0 else f'NO ANSWER {code}'} (expected: {'seen' if seen else 'not seen'}): {name}: {len(failed(said))} failed, {failed(said)[:2]}", flush=True)
                    if (code == 1) is not seen or code not in (0, 1):
                        bad.append(name)
                        print(said)
    finally:
        LEARN.write_text(text)
    print(f"{len(FAULTS)} faults; not as expected: {bad}")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
