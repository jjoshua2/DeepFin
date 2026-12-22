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

A resume works out the audits of the sealed generations in several processes, which have ended before its first GPU job
(scripts/run_ahead.py; the environment's RUN_AUDIT_PROCESSES, 1 to 8).

Exit 0 is the end seal, exit 75 a resumable stop, exit 13 a terminal stop. Nothing is deleted.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import run_ahead, run_checks, run_panel, run_table, vm_control, vn_checks, vn_control, vp_checks, vp_control, vp_panel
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
    ahead: run_ahead.Ahead | None = None

    @staticmethod
    def of(checks: Checks) -> type[Run]:
        class Bound(Run):
            CHECKS = checks

            @staticmethod
            def planned(si: dict) -> list[dict]:
                return vp_control.plan_of(si, checks)

        return Bound

    # The audits of a resume
    def sealed_jobs(self) -> list[dict]:
        """The generations that an earlier attempt sealed: their output is complete and their last record is a success."""
        return [s for s in self.plan if s["kind"] == "generation" and os.path.lexists(self.dest(s) / vm_control.completion_file(s))
                and (found := self.records(s["label"])) and vm_control.sealed(found[-1][1])]

    def parallel(self) -> bool:
        return self.live

    def asked_to_pause(self) -> str | None:
        """What also pauses a run before a job: a signal or a marker. The clocks, the disk and the memory are judged there only."""
        if vn_control._signals:
            return "signal"
        return "marker" if any(os.path.lexists(p) for p in vn_control.markers(self.si)) else None

    def finish(self) -> dict:
        """VP's walk. The rows that it will ask for first are worked out side by side (scripts/run_ahead.py), in the walk's order."""
        jobs = self.sealed_jobs() if self.parallel() else []
        count = min(run_ahead.processes(), len(jobs))
        if count > 1 and vn_control.mem_available_kib() < vn_control.MEMORY_KIB:
            print("too little memory for a parallel audit (a job needs as much): the walk audits by itself", flush=True)
            count = 1
        if count > 1:
            work: list[tuple] = []
            for line, g in ((s["line"], s["generation"]) for s in jobs):
                work.append((run_ahead.audit, line, g))
                nets = (vn_checks.fork(self.si, line), g) if line in self.drift else ()
                work += [w for k in nets if (w := (run_ahead.values, line, k)) not in work]
            print(f"auditing {len(jobs)} sealed generations with {count} processes", flush=True)
            self.ahead = run_ahead.Ahead(self.run, work, count, self.asked_to_pause)
        try:
            return super().finish()
        finally:
            if self.ahead is not None:
                self.ahead.end()

    def end_ahead(self) -> None:
        if self.ahead is not None:
            ahead, self.ahead = self.ahead, None
            ahead.close()
            print(f"the parallel audit took {ahead.took():.0f} s, and all its processes have ended", flush=True)

    def launch(self, request: dict, log: Path, reserve: int, need: int) -> dict:
        """VN's, the only place that starts a GPU job: nothing of the audit is left by then."""
        self.end_ahead()
        return super().launch(request, log, reserve, need)

    def audit(self, spec: dict) -> dict:
        key = (run_ahead.audit, spec["line"], spec["generation"])
        return self.ahead.take(*key) if self.ahead is not None and key in self.ahead else super().audit(spec)

    def values(self, line: str, g: int) -> Any:
        key = (run_ahead.values, line, g)
        return self.ahead.take(*key) if self.ahead is not None and key in self.ahead else super().values(line, g)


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
        run_ahead.processes()  # a setting that no resume could use is refused here, before anything is done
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
