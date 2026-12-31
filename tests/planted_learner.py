"""Faults planted one at a time in the learner's change; tests/test_learner_refusals.py must see each. This branch only."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEARN = ROOT / "chess_anti_engine/simple_rl/learn.py"
T = "tests/test_learner_refusals.py"
REFUSED = f"{T}::test_a_setting_that_does_nothing_or_fails_late_is_refused"
PASSES = f"{T}::test_a_setting_that_is_read_passes"
PINNED = f"{T}::test_the_loop_refuses_it_before_the_run_is_pinned"
SEAL = f"{T}::test_the_files_are_on_the_disk_before_the_seal_that_vouches_for_them"
PROBE = f"{T}::test_a_kill_while_the_probe_is_written_leaves_no_probe"
NAMES = f"{T}::test_the_names_of_the_optimizers_are_the_trainers"
SYNC = "    if resume_files:\n        # The seal vouches for the nets: without this a crash of the machine can keep it and lose them.\n        _make_durable(out_dir, [out_dir])\n"

FAULTS: list[tuple[str, str, str, list[str]]] = [
    ("no source is checked", "        self._validate_unread_sources()\n", "", [REFUSED, PINNED]),
    ("no rate is checked", "        self._validate_rates()\n", "", [REFUSED, PINNED]),
    ("the temperature is not checked", "        self.validate_policy_target_temp()\n        if self.optimizer_state", "        if self.optimizer_state", [REFUSED]),
    ("the temperature is compared with 1 only", "            retemper_main_policy_target(torch.ones(1, 2), temp=self.policy_target_temp)\n", "            assert retemper_main_policy_target, torch\n", [REFUSED, PINNED]),
    ("any optimizer passes", "if str(self.optimizer).lower() not in OPTIMIZERS:", "if False:", [REFUSED, PINNED]),
    ("the optimizer's case counts", "if str(self.optimizer).lower() not in OPTIMIZERS:", "if self.optimizer not in OPTIMIZERS:", [PASSES]),
    ("an optimizer is missing", '"aurora", "soap")\nWEIGHT', '"aurora")\nWEIGHT', [NAMES]),
    ("any optimizer state passes", "if self.optimizer_state not in OPTIMIZER_STATES:", "if False:", [REFUSED]),
    ("any decay mode passes", "if str(self.weight_decay_mode).lower() not in WEIGHT_DECAY_MODES:", "if False:", [REFUSED]),
    ("the floor is ignored again", 'if self.lr_schedule == "flat" and self.lr_floor is not None and', "if False and", [REFUSED, PINNED]),
    ("a floor that equals the rate is refused", " and float(self.lr_floor) != float(self.lr):", ":", [PASSES]),
    ("the floor of a cosine is refused", 'if self.lr_schedule == "flat" and self.lr_floor is not None', "if self.lr_floor is not None", [PASSES]),
    ("NaN passes", "if not math.isfinite(float(rate)) or float(rate) < 0", "if float(rate) < 0", [REFUSED]),
    ("a negative rate passes", " or float(rate) < 0 or (above_zero", " or (above_zero", [REFUSED]),
    ("a rate of 0 passes", " or (above_zero and float(rate) == 0):", ":", [REFUSED]),
    ("a warm-up of -3 steps", "if int(self.warmup_steps) < 0:", "if False:", [REFUSED]),
    ("a start without a warm-up", "if float(self.warmup_start) != 0 and int(self.warmup_steps) == 0:", "if False:", [REFUSED, PINNED]),
    ("a start with a warm-up is refused", "if float(self.warmup_start) != 0 and int(self.warmup_steps) == 0:", "if float(self.warmup_start) != 0:", [PASSES]),
    ("the draw source counts beside the stored value", 'survivor = search and self.value_search_source == "survivor_q"', "survivor = search", [REFUSED]),
    ("the reference counts beside the actor's prior", 'mixes and self.prior_mix_source == "reference",', "mixes,", [REFUSED]),
    ("one KL weight does not count", "float(self.kl_policy) > 0 or float(self.kl_wdl) > 0,\n", "float(self.kl_policy) > 0,\n", [PASSES]),
    ("no sync before the seal", SYNC, "", [SEAL]),
    ("the supervised phase syncs too", SYNC, SYNC.replace("if resume_files:", "if True:"), [SEAL]),
    ("a sealed file is written after the sync", SYNC, SYNC + "        np.savez(out_dir / PRESENTED, other=np.zeros(1))\n", [SEAL]),
    ("the probe is written in place", "    with tmp.open(\"wb\") as fh:\n        np.savez(fh, **arrays)", "    tmp = path\n    with tmp.open(\"wb\") as fh:\n        np.savez(fh, **arrays)", [PROBE]),
]


def plays(test: str) -> tuple[int, str]:
    """pytest's exit code: 0 all passed, 1 a test failed; anything else is no answer."""
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "", test], cwd=ROOT, capture_output=True, text=True, check=False)
    return r.returncode, r.stdout[-2500:] + r.stderr[-500:]


def main() -> int:
    bad: list[str] = []
    for test in sorted({t for *_, tests in FAULTS for t in tests}):
        code, said = plays(test)
        print(f"without a fault: {'passes' if code == 0 else f'NO PASS ({code})'}  {test}", flush=True)
        if code != 0:
            print(said)
            return 2
    text = LEARN.read_text()
    for name, there, fault, tests in FAULTS:
        if text.count(there) != 1:
            print(f"NOT PLANTED ({text.count(there)} places): {name}")
            bad.append(name)
            continue
        LEARN.write_text(text.replace(there, fault))
        try:
            for test in tests:
                code, said = plays(test)
                failed = [x[:200] for x in said.splitlines() if x.startswith(("FAILED", "ERROR"))]
                print(f"{'seen' if code == 1 else 'NOT SEEN'}: {name}: {len(failed)} failed, first: {failed[:1]}", flush=True)
                if code != 1:
                    bad.append(f"{name}: {test}")
                    print(said)
        finally:
            LEARN.write_text(text)
    print(f"{len(FAULTS)} faults, not seen or not planted: {bad}")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
