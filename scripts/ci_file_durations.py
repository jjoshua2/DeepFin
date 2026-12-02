#!/usr/bin/env python3
"""Regenerate tests/ci_file_durations.json from CI junit reports.

    python scripts/ci_file_durations.py <dir-or-xml>...

Pass the downloaded ``cpu-test-results*`` artifacts (directories are searched
for ``cpu.xml`` and ``cpu-serial.xml``). The file only balances the shards of
``scripts/validate.py cpu --shard K/N``; it never decides which tests run.

Each directory argument is one CI run (all its shards' reports beneath it);
loose ``.xml`` arguments together count as one more run.
Several runs are AVERAGED per file: one run's timings swing by up to ~1.5x
between runners, so a partition fitted to a single run can be worse than the
stale one on the next run.

    python scripts/ci_file_durations.py run_a/ run_b/ run_c/
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
REPORT_PHASE = {"cpu.xml": "xdist", "cpu-serial.xml": "serial"}


def durations_from_junit(reports: list[Path]) -> dict[str, dict[str, float]]:
    """Seconds per test file, summed over its test cases, keyed by phase."""
    totals: dict[str, dict[str, float]] = {"serial": {}, "xdist": {}}
    for report in reports:
        phase = totals[REPORT_PHASE[report.name]]
        for case in ET.parse(report).getroot().iter("testcase"):
            # classname is the dotted module, plus the class for a method.
            parts = (case.get("classname") or "").split(".")
            module = next((index for index, part in enumerate(parts) if part.startswith("test_")), None)
            if module is None:
                continue
            name = "/".join(parts[:module + 1]) + ".py"
            phase[name] = phase.get(name, 0.0) + float(case.get("time") or 0.0)
    return {phase: {name: round(seconds, 1) for name, seconds in sorted(files.items())}
            for phase, files in totals.items()}


def average_runs(runs: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    """Per-file mean over runs. A file absent from a run counts 0 there: every
    run covers the whole suite, so absence means the file did not exist yet."""
    phases = ("serial", "xdist")
    return {phase: {name: round(sum(run[phase].get(name, 0.0) for run in runs) / len(runs), 1)
                    for name in sorted(set().union(*(run[phase] for run in runs)))}
            for phase in phases}


def main(argv: list[str]) -> int:
    # Each directory is one run; loose .xml files together form one more run.
    loose = [Path(arg) for arg in argv if not Path(arg).is_dir()]
    runs = [sorted(found for found in Path(arg).rglob("*.xml") if found.name in REPORT_PHASE)
            for arg in argv if Path(arg).is_dir()] + [loose]
    runs = [reports for reports in runs if reports]
    if not runs:
        print(__doc__, file=sys.stderr)
        return 2
    out = ROOT / "tests/ci_file_durations.json"
    durations = average_runs([durations_from_junit(reports) for reports in runs])
    out.write_text(json.dumps(durations, indent=0, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)} from {sum(map(len, runs))} reports over {len(runs)} run(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
