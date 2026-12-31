"""Side branch only: the new tests, their neighbours, main's code, and faults that the new tests must find."""
import subprocess
import sys
from pathlib import Path

NEW = ["tests/test_old_loop_start_file_and_regret_limits.py"]
NEAR = ["tests/" + x for x in (
    "test_pid_node_invariants.py", "test_pid_live_bounds_zero_outcome.py", "test_pid_inverse_regret.py",
    "test_pid_nodes_ease_yaml.py", "test_difficulty_state.py", "test_trainable_init.py", "test_fresh_rl_handoff.py",
    "test_config_yaml.py", "test_startup_only_config_keys.py", "test_construction_only_config_keys.py",
    "test_config_consumer_defaults.py", "test_resume_completeness.py", "test_checkpoint_resume_cursor.py",
    "test_simple_rl_stockfish_mix.py", "test_driver_config_coverage.py", "test_retired_config_keys.py",
)]
PID, INIT, YAML = ("chess_anti_engine/" + x for x in ("stockfish/pid.py", "tune/trainable_init.py", "utils/config_yaml.py"))
# (name, file, what stands there, what is planted)
FAULTS = [
    ("the missing file is only printed", INIT, "raise RuntimeError(\n            f\"bootstrap_checkpoint names", "return print(\n            f\"bootstrap_checkpoint names"),
    ("a folder counts as a file", INIT, "if not bp.is_file():", "if not bp.exists():"),
    ("a resume needs the start file", INIT, "tc.bootstrap_checkpoint and ckpt is None and (not", "tc.bootstrap_checkpoint and (not"),
    ("a salvage start needs the start file", INIT, "ckpt is None and (not restore.seed_warmstart_used)", "ckpt is None"),
    ("the message does not say where it looked", INIT, "{bp.absolute()}", "{bp}"),
    ("the loader does not check", YAML, "    _check_pid_regret_limits(flat)\n    _check_self", "    _check_self"),
    ("the loader has another floor for an absent key", YAML, 'flat.get("sf_pid_wdl_regret_min", 0.01)', 'flat.get("sf_pid_wdl_regret_min", 0.0)'),
    ("the loader has another ceiling for an absent key", YAML, 'flat.get("sf_pid_wdl_regret_max", 1.0)', 'flat.get("sf_pid_wdl_regret_max", 2.0)'),
    ("the build does not check", PID, "    limits = regret_limits(raw_lo, raw_hi)\n    if limits is None:\n        raise",
     "    limits = regret_limits(raw_lo, raw_hi) or (0.6, 0.05)\n    if limits is None:\n        raise"),
    ("a swapped pair is a pair", PID, "if out[0] <= out[1] else None", "if out else None"),
    ("equal limits are refused", PID, "if out[0] <= out[1] else None", "if out[0] < out[1] else None"),
    ("nan is a limit", PID, "        if not math.isfinite(value):\n            return None\n        out", "        out"),
    ("true is a limit", PID, "if isinstance(raw, bool) or not isinstance(raw,", "if not isinstance(raw,"),
    ("the value is not clamped", PID, "self.wdl_regret = old_regret  # the setter clamps", "pass"),
    ("the lever keeps its old ceiling", PID, "self.regret_lever.min_value, self.regret_lever.max_value = limits", "self.regret_lever.min_value = limits[0]"),
    ("a regret that is not steered moves", PID, "            if self._regret_enabled:\n                self.wdl_regret = old", "            if True:\n                self.wdl_regret = old"),
    ("the same limits are logged again", PID, "elif limits != (self.wdl_regret_min, self.wdl_regret_max):", "else:"),
    ("bad limits end the trial", PID, "        if limits is None:\n            _LOG.warning(", "        if limits is None:\n            raise ValueError("),
]


def tests(files: list[str], *more: str) -> tuple[int, str]:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *more, *files], capture_output=True, text=True, check=False)
    return r.returncode, r.stdout + r.stderr


def main() -> int:
    part = sys.argv[1]
    if part == "lint":
        return subprocess.run(["./scripts/lint.sh"], check=False).returncode
    if part == "tests":
        code, said = tests([*NEW, *NEAR], "-ra", "--durations=10")
        print(said[-40000:])
        return code
    if part == "main":  # the new tests on main's code: these must fail
        subprocess.run(["git", "checkout", "origin/main", "--", PID, INIT, YAML], check=True)
        code, said = tests(NEW, "-rA")
        print("\n".join(x for x in said.splitlines() if x.startswith(("FAILED", "PASSED", "ERROR"))))
        return 0 if code == 1 else 1
    bad = 0
    for name, file, there, planted in FAULTS:
        at = Path(file)
        text = at.read_text()
        if text.count(there) != 1:
            print(f"NOT PLANTED ({text.count(there)} places): {name}")
            bad += 1
            continue
        at.write_text(text.replace(there, planted))
        try:
            code, said = tests(NEW)
        finally:
            at.write_text(text)
        last = [x[:170] for x in said.splitlines() if x.startswith(("FAILED", "ERROR"))]
        print(f"{'found' if code == 1 else 'NOT FOUND'}: {name}: {len(last)} {last[:2]}", flush=True)
        bad += code != 1
    print("bad:", bad)
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
