"""The operator's two read-only commands for run VP (docs/experiments, the VP record) and for every run with a table
(scripts/runs), which the name of ``--run`` chooses. CPU only.

Neither starts a job, writes a file, makes a run directory or takes a permit (as scripts/vo_operator.py, whose arguments
these are; ``--parent`` is the sealed VO run and ``--decision`` its deciding panel's decision file).

    before-permit --run R --bank B --gpu-python P --vsc V --parent VO --end-sha256 E --decision D --decision-sha256 S
        Before the permit is written: every check ``vp_control.py run`` makes of a permit and of the real parent, at this
        worktree's revision. Needs the supervisor's interpreter (CPython 3.13 with CPU-only PyTorch). Prints one JSON
        object; its ``permit`` is the content of the permit that was checked. Exit 0 only if all passed and the disk has
        the room the claim needs.
        With ``--continues F`` before the action, F the stopped first part (scripts/vp_continue.py): the permit continues it, and all of F is
        audited as ``verify`` does (about 15 s a generation), so that the claim finds nothing new.
        With ``--line-permit L`` before the action, for a link of a chain (scripts/run_chain.py): L is the permit of its line.
        ``--decision`` and its digest are then the reading's that is due at the parent's end, and are left out when none is.
        With ``--identity-played K`` too: the link makes no identity collect, because the sealed link K has made it (scripts/run_identity.py).

    first --run R
        While the run goes on: the supervisor's own audit of each line's first two sealed generations (of a continued run:
        the first two that its second part made), and what this run's
        proofs read there (the value target, the visits, the calls a ply, the scale, the rates), with the resignation
        threshold, the target batch its searches were built with, the supervisor's banked value drift (null for H, which has
        none, and until the supervisor has read it), the job's seconds and a digest of the games (A's and B's first collects
        are the same job, so theirs must be equal), one JSON line each. A generation its child rejected is shown with its
        reason. About 20 s a generation. Exit 0 when at least one is sealed and all pass.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import vo_operator, vp_checks, vp_continue, vp_control
from scripts.tied_prepare import COLLECT, check, read, sha
from scripts.vlc_checks import INVALID
from scripts.vm_control import NS
from scripts.vn_checks import job_label, seam
from scripts.vn_control import games_digest


def seconds(run: Path, label: str) -> float | None:
    """Elapsed time of the job that made the generation; None before its record is written or when it is unknown."""
    done = [r["end"] - r["begin"] for p in sorted((run / "jobs").glob(f"{label}_a*.json"))
            if (r := read(p))["code"] == 0]
    return round(done[-1] / NS, 1) if done else None


def drift(run: Path, label: str) -> dict | None:
    """The banked reading of the generation, without its name and its net's digest."""
    path = run / vp_control.DRIFT / f"{label}.json"
    return {k: x for k, x in read(path).items() if k not in ("generation", "net")} if os.path.lexists(path) else None


def reading(run: Path, line: str, g: int, checks: Any = vp_checks) -> dict:
    out: dict = {"generation": job_label(line, g), "passes": False}
    gen = run / line / f"loop/gen_{g:04d}"
    if os.path.lexists(gen / INVALID):
        return {**out, "rejected": read(gen / INVALID)}
    try:
        row = checks.check_generation(run, line, g)
    except (ValueError, KeyError, TypeError) as exc:
        return {**out, "refused": f"{type(exc).__name__}: {exc}"}
    return {**out, "passes": True, "games": row["games"], "rows": row["rows"], "resigned": row["resigned"],
            "false_resignations": row["wrong"], "resign_threshold": read(gen / "collect/stats.json")["resign"]["threshold"],
            "target_batch": read(gen / "collect/manifest.json")["config"]["dataclasses"]["search"]["gumbel_target_batch"],
            "value_drift": drift(run, job_label(line, g)), "seconds": seconds(run, job_label(line, g)),
            "games_sha256": games_digest(gen / "collect" / COLLECT["games"]), "value_ratio": row["value_ratio"], "lever": row["lever"]}


def before_permit(a: argparse.Namespace, checks: Any = vp_checks, control: Any = vp_control) -> dict:
    more: dict = {} if a.continues is None else {"predecessor": vp_continue.permit_entry(a.continues)}
    if a.line_permit is not None:
        more["line_permit"] = {"file": str(a.line_permit), "sha256": sha(a.line_permit)}
    if a.identity_played is not None:
        more["identity_played"] = {"run": str(a.identity_played), "end_sha256": sha(a.identity_played / "end.json")}
    if a.programs is not None:
        more["programs"] = str(a.programs)
    check((a.decision is None) is (a.decision_sha256 is None) and (a.decision is not None or a.line_permit is not None),
          "--decision and --decision-sha256 belong together, and only a chain's link goes without")
    if a.decision is None:
        more["parent"] = {"run": str(a.parent), "end_sha256": a.end_sha256, "decision": None}
    out = vo_operator.before_permit(a, checks, control, more)
    if "predecessor" in more:
        first_part = vp_control.Before(vp_continue.bind(more["predecessor"]), False)
        rows = first_part.walk()
        out["first_part"] = {"sealed": {x: [r["generation"] for r in rows[x]] for x in rows}, "failed": first_part.failures,
                             "job_hours": round(sum(r["ns"] for r in first_part.trace) / NS / 3600, 3)}
    return out


def first(run: Path, checks: Any = vp_checks) -> list[dict]:
    si = read(run / "start.json")
    check(checks.registered(si), f"not a {checks.RUN_PREFIX} run of this revision's table")
    wanted = [(line, g) for line, g in checks.schedule({k: si["table"][k] for k in si["lines"]}, si["bases"])
              if 0 < g - seam(si, line) <= 2]
    return [reading(run, line, g, checks) for line, g in wanted
            if any(os.path.lexists(run / line / f"loop/gen_{g:04d}" / x) for x in ("phase.json", INVALID))]


def parser() -> argparse.ArgumentParser:
    p = vo_operator.parser(__doc__, decision=False)
    p.add_argument("--line-permit", type=Path, help="given before the action: the permit of a chain's line")
    p.add_argument("--identity-played", type=Path, help="given before the action: the sealed link whose identity collect this one names (scripts/run_identity.py)")
    p.add_argument("--programs", type=Path, help="given before the action: the folder of compiled programs that the links share (scripts/run_control.py)")
    p.add_argument("--continues", type=Path, help="given before the action: the stopped first part")
    return p


def command(a: argparse.Namespace, checks: Any = vp_checks, control: Any = vp_control) -> int:
    if a.action == "before-permit":
        return vo_operator.report(before_permit(a, checks, control))
    rows = first(a.run, checks)
    for row in rows:
        print(json.dumps(row, sort_keys=False))
    return 0 if rows and all(row["passes"] for row in rows) else 1


def main() -> int:
    a = parser().parse_args()
    if re.fullmatch(f"(?!{vp_checks.RUN_PREFIX}-)[A-Z][A-Z]-.+", a.run.name) is None:  # no name of a run with a table
        return command(a)
    from scripts import run_checks, run_control

    checks = run_checks.of_run(a.run)
    return command(a, checks, run_control.Command(checks))


if __name__ == "__main__":
    sys.exit(main())
