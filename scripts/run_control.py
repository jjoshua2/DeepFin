"""CPU supervisor and deterministic recount of a run that is described by a table (scripts/runs/<name>.py).

VP's supervisor (scripts/vp_control.py) with its own command and child: the walk, the stops of an arm, the pauses, the value drift
readings, the recovery and the recount are VP's, VO's and VN's code. The name of the permit's run chooses the table, and the
start record binds the table's digest. What differs from VP follows from the table: the lines, the parent and which line of it
is continued, the limits, and whether the value drift stop applies to the control, where it ends the run.

The parent is a sealed run with its deciding panel's decision, named in the permit: VP, or an earlier run with a table.
Commands (absolute paths, CPython 3.13 with CPU-only PyTorch):

    run     --permit P --sha256 S                       single use: claims the run and starts it
    resume  --permit P --sha256 S --start-sha256 T      after a host stop or a deliberate pause
    verify  --permit P --sha256 S --end-sha256 E        offline; prints continue_from and elapsed time per line

Exit 0 is the end seal, exit 75 a resumable stop, exit 13 a terminal stop. Nothing is deleted.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import run_checks, run_panel, run_table, vn_control, vp_checks, vp_control, vp_panel
from scripts.run_checks import Checks
from scripts.tied_prepare import check, read, sha

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "scripts/run_control.py"
PHASE = ROOT / "scripts/rl_run_phase.py"
TOOL, TAG = "rl_run_phase", "RUN"


def recount_decision(run: Path, bank: Path, decision: Path, end_sha: str, kind: str) -> dict:
    """The decision of the parent, a run of this kind, recounted by its own panel."""
    panel = vp_panel if kind == vp_checks.RUN_PREFIX else run_panel.Panel(run_checks.of_parent(kind))
    return vp_checks.recount_decision(run, bank, decision, end_sha, panel)


class Run(vp_control.Run):
    """VP's walk over a table's lines, with this command and child. ``of`` binds the table."""

    CONTROL, PHASE, TOOL, TAG = CONTROL, PHASE, TOOL, TAG

    @staticmethod
    def of(checks: Checks) -> type[Run]:
        class Bound(Run):
            CHECKS = checks

            @staticmethod
            def planned(si: dict) -> list[dict]:
                return vp_control.plan_of(si, checks)

        return Bound

    def audit(self, spec: dict) -> dict:
        """VP's; a recount also finds a line's hard starts again: every mistake from the sealed scores, and a sample from the engine
        and the net."""
        row = super().audit(spec)
        if not self.live and self.CHECKS.t.lines[spec["line"]].starts:
            self.CHECKS.phase(self.run, spec["line"], spec["generation"]).lists.audit(spec["generation"], full=True)
        return row


class Command:
    """What vn_control.command and vo_operator.before_permit ask of a run's supervisor, for one table."""

    def __init__(self, checks: Checks | None = None) -> None:
        self.checks = checks

    @property
    def Run(self) -> type[Run]:
        check(self.checks is not None, "no permit was read")
        assert self.checks is not None
        return Run.of(self.checks)

    def authorization(self, permit: Path, pin: str) -> dict:
        check(permit.is_absolute() and sha(permit) == pin, "external permit digest")
        a = read(permit)
        self.checks = run_checks.of_run(Path(str(a["run"])))
        return {**self.registered_start(a), "permit": str(permit), "pin": pin}

    def registered_start(self, a: dict) -> dict:
        """VP's start fields under the table, with its digest and the free GPU memory that a job needs beside a foreign one."""
        checks = self.Run.CHECKS
        run_table.check_record(checks.t.table)
        start = vp_control.registered_start(a, checks, recount_decision)
        return {**start, "definition": dict(checks.definition), "shared_need_mib": checks.shared_need_mib(start["parent"], start["table"])}

    def plan_of(self, si: dict) -> list[dict]:
        return self.Run.planned(si)

    def claim_need(self, si: dict, jobs: list[dict]) -> int:
        """For vo_operator.before_permit, which asks here what else the claim will refuse."""
        self.Run.CHECKS.fits_the_card(si["parent"], si["table"])
        self.Run.CHECKS.say_hours(si["parent"])
        return vp_control.claim_need(si, jobs, self.Run.CHECKS.LIMITS)

    @staticmethod
    def canonical(action: str, permit: str, pin: str, start_sha: str | None = None) -> list[str]:
        return vn_control.canonical(action, permit, pin, start_sha, CONTROL)

    def claim(self, a: dict, argv: list[str]) -> int:
        self.Run.CHECKS.fits_the_card(a["parent"], a["table"])  # here and not in ``authorization``: verify needs no GPU
        self.Run.CHECKS.say_hours(a["parent"])
        return vp_control.claim(a, argv, self.Run)

    def recount(self, a: dict, seal: str) -> dict:
        return vp_control.recount(a, seal, self.Run)


def main(this: Any = None) -> int:
    return vn_control.command(this or Command())


if __name__ == "__main__":
    sys.exit(main())
