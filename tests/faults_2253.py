"""Planted faults for pull request 2253: each is put in alone, and the new tests must fail. The first run, without one, must pass."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

BRIDGE = ["tests/test_long_line_bridge_3255_record.py", "tests/test_run_table_record.py"]
NUMBERS = ["tests/test_simple_rl_lineage.py", "-k", "order_of_their_numbers"]
LX, COMMON, LOOP = "scripts/runs/lx.py", "chess_anti_engine/simple_rl/common.py", "scripts/simple_rl_loop.py"
RECORD, PLAN = "docs/experiments/2026-12-30-rl-long-line-bridge-at-3255.md", "docs/experiments/2026-12-24-rl-long-line-after-2175.md"
OLD_GLOB = 'sorted(Path(run_dir).glob("gen_[0-9][0-9][0-9][0-9]"))'
FAULTS = [
    (LX, '"kind": "LV-09"', '"kind": "LV-08"', BRIDGE),
    (LX, '"kind": "LV-09"}}', '"kind": "LV-09", "last_reading": [30.0, None]}}', BRIDGE),
    (LX, '"kind": "LV-09"}}', '"kind": "LV-09"}, "chain": {**LW["chain"], "links": 6}}', BRIDGE),
    (LX, '"kind": "LV-09"}}', '"kind": "LV-09"}, "block": {**LW["block"], "generations": 24}}', BRIDGE),
    (RECORD, "| **+22** | **61%** |", "| **+22** | **89%** |", BRIDGE),
    (RECORD, "about 160 GiB, and 1.6 more", "about 150 GiB, and 1.6 more", BRIDGE),
    (PLAN, "a stage, 840 generations from A-3735", "a stage, 720 generations from A-3735", BRIDGE),
    (COMMON, "gen_[0-9]{4,}", "gen_[0-9]{4}", NUMBERS),
    (COMMON, "gen_[0-9]{4,}", "gen_.*", NUMBERS),
    (COMMON, ", key=lambda d: int(d.name[4:]))", ")", NUMBERS),
    (COMMON, "if GENERATION_DIR.fullmatch(d.name):\n            return d.parent", "if len(d.name) == 8 and GENERATION_DIR.fullmatch(d.name):\n            return d.parent", NUMBERS),
    ("chess_anti_engine/simple_rl/lineage.py", "for gdir in generation_dirs(run_dir)", f"for gdir in {OLD_GLOB}", NUMBERS),
    ("chess_anti_engine/simple_rl/evaluate.py", "for gen_dir in generation_dirs(run_dir)", f"for gen_dir in {OLD_GLOB}", NUMBERS),
    (LOOP, 'newest_sealed(run, "eval")', 'max(run.glob("gen_*/eval/manifest.json"), default=None)', NUMBERS),
    (LOOP, 'newest_sealed(run, "collect")', 'max(run.glob("gen_*/collect/manifest.json"), default=None)', NUMBERS),
    (LOOP, "for gen in reversed(generation_dirs(run)):", 'for gen in sorted(run.glob("gen_*"), reverse=True):', NUMBERS),
    (LOOP, "for gen in generation_dirs(source_run_dir):", 'for gen in sorted(source_run_dir.glob("gen_*")):', NUMBERS),
]


def passes(tests: list[str]) -> tuple[bool, str]:
    r = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests], capture_output=True, text=True, check=False)
    said = [x for x in r.stdout.splitlines() if x.startswith(("FAILED", "ERROR")) or " passed" in x or " failed" in x]
    return r.returncode == 0, " / ".join(x[:170] for x in said[-3:])


def main() -> int:
    bad = 0
    for tests in (BRIDGE, NUMBERS):
        good, said = passes(tests)
        print("no fault:", "passes" if good else "FAILS", said, flush=True)
        bad += not good
    for file, old, new, tests in FAULTS:
        path = Path(file)
        text = path.read_text()
        assert text.count(old) == 1, (file, old, text.count(old))
        try:
            path.write_text(text.replace(old, new))
            good, said = passes(tests)
        finally:
            path.write_text(text)
        print("NOT SEEN" if good else "seen", f"{path.name}: {new[:90]!r}:", said, flush=True)
        bad += good
    print(f"{len(FAULTS)} faults, {bad} things wrong")
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
