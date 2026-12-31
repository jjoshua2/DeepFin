"""CPU supervisor and deterministic recount for VP: the lines of scripts/vp_checks.py continued from a sealed VO run.

VO's supervisor (scripts/vo_control.py) with its own command, child, checks and table; the walk, the pauses, the failure
caps and the recovery are VN's code. New here:

  - A generation of B or H that its child's own check rejects (exit 12, a well-formed ``invalid.json``, no receipt) ends
    that line and no other. The files stay where they are, no later job reads them, and the line's later places in the
    order are skipped, by this walk and by every resume. In the first RESTART_ROUNDS rounds the supervisor also sets the
    run's own PAUSE marker and leaves with exit 75 before the next job, so that the record's restart rule can still be
    used; without the marker a resume goes on without the line. A stop (a signal, a pause marker) that arrives while the
    rejected child is still shutting down changes none of this: the child's own evidence, when complete, decides, and the stop
    ends the walk before the next job. The same rejection of A stops the run, and so does everything the child did not
    reject and the supervisor does: then the two disagree, and nothing more is run on that.
  - B ends when the value of its averaged net on the probe's first positions moved, in the mean of the absolute changes, by
    more than vp_values.DRIFT_MAX from its previous generation's (F's last for the first). Every reading is banked in
    ``value_drift``, and every later walk recomputes it and judges the stop again. A's is read beside it and stops nothing.
    A reading whose writing was cut short is moved aside by the resume and made again.
  - The run pauses (exit 75) when less than vp_values.DISK_FLOOR_GIB is free, between two jobs or inside one.
  - A job may start beside foreign GPU processes while the owner allows it (the gate's ``OK shared``). What the gate saw at the
    start of every job (the foreign processes, the memory in use, the utilisation) is in the job's log, its record and the
    end seal's job list, and the time reports list each line's shared generations. The gate looks once. When a foreign job takes
    the memory later and the child says in its log that the card had too little, the run pauses (75) and does not count a
    failure: the resume plays the generation again, as after a signal. The run says how often that happened to the job. After
    the third time its child is started with ``--own-gpu``: it waits for a card that nobody holds, and when it runs out of
    memory there, that is its own failure and is counted.
  - A permit with a ``predecessor`` continues VP's stopped first part (scripts/vp_continue.py): the walk goes through that
    part's records and generations first (``Before``), then through the jobs that are left, as one run.

The parent (a sealed VO run and its deciding panel's decision file) is named in the permit; vp_checks binds it.
Commands (absolute paths, CPython 3.13 with CPU-only PyTorch):

    run     --permit P --sha256 S                       single use: claims the run and starts it
    resume  --permit P --sha256 S --start-sha256 T      after a host stop or a deliberate pause
    verify  --permit P --sha256 S --end-sha256 E        offline; prints continue_from and elapsed time per line

Exit 0 is the end seal, exit 75 a resumable stop, exit 13 a terminal stop. Every validated generation prints one
``health`` JSON line with its line name. Nothing is deleted.

A later run (scripts/run_control.py) shares this walk: what is VP's own is read from ``Run.CHECKS``, and the claim and the recount
take the later run's class.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import vn_control, vo_control, vp_checks, vp_continue, vp_proofs
from scripts import vp_values as v
from scripts.tied_prepare import check, read, regular, sha
from scripts.vlc_checks import EXIT_INVALID, INVALID
from scripts.vm_control import GIB, IDENTITY_LABEL, boot_id, completion_file
from scripts.vn_checks import fork, job_label, seam

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "scripts/vp_control.py"
PHASE = ROOT / "scripts/rl_vp_phase.py"
TOOL, TAG = "rl_vp_phase", "VP"
recount_decision = vp_checks.recount_decision  # replaced in tests: the recount plays no part in the schedule

STAGES = ("settings", "collect", "train")  # where the child's own check can reject a generation (rl_vn_phase.produce)
RESTART_ROUNDS = 2  # the rounds in which the record's restart rule may answer a rejection
DRIFT = "value_drift"  # the readings' folder in the run
DRIFT_AGREES = 1e-3  # a recount on another host may differ in the last digits; the stop is judged on the banked reading


def plan_of(si: dict, checks: Any = vp_checks) -> list[dict]:
    return vo_control.plan_of(si, checks)


def canonical(action: str, permit: str, pin: str, start_sha: str | None = None) -> list[str]:
    return vn_control.canonical(action, permit, pin, start_sha, CONTROL)


def authorization(permit: Path, pin: str) -> dict:
    check(permit.is_absolute() and sha(permit) == pin, "external permit digest")
    return {**registered_start(read(permit)), "permit": str(permit), "pin": pin}


def registered_start(a: dict, checks: Any = vp_checks, recount: Any = None) -> dict:
    """VO's start fields under this run's table, with the run-level settings and the disk floor, and the stopped run that
    a permit with a ``predecessor`` continues. Writes nothing."""
    check(vn_control.OVERLAP_VALIDATION is False, "overlapped validation stays off in this run")
    start = {**vo_control.registered_start({k: x for k, x in a.items() if k != "predecessor"}, checks, recount or recount_decision),
             "run_collect": dict(checks.LIMITS.RUN_COLLECT), "disk_floor": checks.LIMITS.DISK_FLOOR_GIB * GIB}
    return vp_continue.continued(start, a["predecessor"]) if "predecessor" in a else start


def claim_need(si: dict, jobs: list[dict], limits: Any = v) -> int:
    """Free space the claim requires: the whole projected use above the run's floor, and never below CLAIM_MIN_GIB."""
    return max(limits.CLAIM_MIN_GIB * GIB, vn_control.projected_bytes(jobs, False, si["lineage_bytes"]) + si["disk_floor"])


class Run(vo_control.Run):
    """VO's walk over this run's table, with the two stops of an arm."""

    CONTROL, PHASE, TOOL, TAG = CONTROL, PHASE, TOOL, TAG
    CHECKS = vp_checks
    GATE_PASSES = vp_checks.GATE_PASSES

    def __init__(self, si: dict, live: bool) -> None:
        super().__init__(si, live)
        self.resumable = (*self.resumable, vp_checks.GPU_MEMORY)
        self.rejected: dict[str, dict] = {}  # line -> the rejection that ended it
        self.drift_limits: dict[str, float | None] = self.CHECKS.drift_limits(si)
        self.drift: dict[str, list[dict]] = {x: [] for x in self.drift_limits}
        self.net_values: dict[str, Any] = {}  # line -> its last read net's values
        self.before = Before(si["predecessor"], live) if "predecessor" in si else None

    @staticmethod
    def planned(si: dict) -> list[dict]:
        return vp_continue.remaining(si["predecessor"], plan_of(si)) if "predecessor" in si else plan_of(si)

    def begun(self) -> dict[str, list[dict]]:
        """A continued run goes on from what its first part left: the rows, the drift readings and the failures count on."""
        if self.before is None:
            return super().begun()
        results = self.before.walk()
        self.drift, self.net_values, self.failures = self.before.drift, self.before.net_values, self.before.failures
        if self.live:
            print(f"continues {self.before.run.name}: its {sum(map(len, results.values()))} sealed generations hold, and "
                  f"{self.failures} failed once", flush=True)
        return results

    def memory_pauses(self, label: str) -> int:
        """How often a foreign job's memory ended this job, in the records walked so far."""
        return sum(j["interrupted"] == vp_checks.GPU_MEMORY and j["name"].rpartition("_a")[0] == label for j in self.trace)

    def argv(self, spec: dict) -> list[str]:
        alone = self.memory_pauses(spec["label"]) >= vp_checks.GPU_MEMORY_PAUSES
        return [*super().argv(spec), *(["--own-gpu"] if alone else [])]

    def classify(self, spec: dict, rec: dict, log_text: str) -> None:
        """VN's, and what the gate saw at the job's start.

        A stop that reached a child after it had rejected its generation, while it was shutting down: the rejection
        stands when its evidence is complete. Otherwise the job stays interrupted, and a resume ends the run.

        A child that started beside a foreign GPU process and says that the card had too little memory: a pause."""
        super().classify(spec, rec, log_text)
        if self.ends_line(spec) and rec["interrupted"] in self.resumable:
            with contextlib.suppress(ValueError):
                self.evidence(spec, rec, log_text)
                rec["invalid"] = True
        state = vp_checks.gpu_state(log_text, self.TAG)
        if rec["interrupted"] == "failed" and not rec["complete"] and vp_checks.memory_taken(log_text, self.TAG):
            rec["interrupted"] = vp_checks.GPU_MEMORY  # a pause each time, and never a failure that is counted
            n = self.memory_pauses(spec["label"]) + 1
            print(f"{spec['label']}: too little GPU memory beside a foreign job, pause {n} of this job for that cause"
                  + ("; its next start asks for the card alone" if n >= vp_checks.GPU_MEMORY_PAUSES else ""), flush=True)
        if state is not None:
            rec["gpu"] = state
            if state["status"] != "OK":
                print(f"{spec['label']} started on a shared GPU " + json.dumps(state, sort_keys=True), flush=True)

    def accept(self, spec: dict, path: Path, rec: dict, reserve: int, refusals: dict[int, int]) -> bool:
        """VN's. What the gate saw goes from the log into the job list. The record, where a supervisor wrote one at the job's
        end, must agree, and a job on a shared GPU must have said it (VP-20261221's jobs, all on ``OK``, say nothing)."""
        done = super().accept(spec, path, rec, reserve, refusals)
        text = path.with_suffix(".log").read_text()
        state = vp_checks.gpu_state(text, self.TAG)
        check((state is not None or f"gpu_gate: {self.TOOL}: OK shared" not in text.splitlines())
              and (rec.get("gpu") == state or rec.get("recovered") is not None), "what the gate saw at the job's start")
        check(rec["interrupted"] != vp_checks.GPU_MEMORY
              or (self.admitted(text) and vp_checks.memory_taken(text, self.TAG) and rec["complete"] is False), "memory a foreign job took")
        if state is not None:
            self.trace[-1]["gpu"] = state
        return done

    # A rejected generation of an arm
    def ends_line(self, spec: dict) -> bool:
        return spec["kind"] == "generation" and spec["line"] != self.CHECKS.CONTROL

    def reject(self, spec: dict, rec: dict, log_text: str) -> None:
        self.rejected[spec["line"]] = self.evidence(spec, rec, log_text)

    def evidence(self, spec: dict, rec: dict, log_text: str) -> dict:
        """One admitted child's rejection of its own generation, from its record, its log and its ``invalid.json``. Its exit
        code is the rejection's, or that of a signal when a stop interrupted it. Anything else of a rejection is terminal
        for the run."""
        line, g, dest = spec["line"], spec["generation"], self.dest(spec)
        check(self.admitted(log_text) and (rec["code"] == EXIT_INVALID or (rec["interrupted"] is not None and rec["code"] < 0)),
              "rejection record")
        why: Any = read(regular(dest / INVALID))
        check(isinstance(why, dict), f"{INVALID} holds no object")
        check(set(why) == {"stage", "generation", "line", "reason"} and why["stage"] in STAGES
              and (why["line"], why["generation"]) == (line, g) and isinstance(why["reason"], str)
              and sum(x.startswith(f"{self.TAG}_INVALID {why['stage']}: ") for x in log_text.splitlines()) == 1
              and not os.path.lexists(dest / completion_file(spec)), "rejection evidence")
        return {"generation": g, "stage": why["stage"], "reason": why["reason"], "invalid": sha(dest / INVALID)}

    def post(self, spec: dict, results: dict[str, list[dict]]) -> dict:
        gone = self.rejected.get(spec["line"]) if spec["kind"] == "generation" else None
        if gone is None:
            return super().post(spec, results)
        marker = self.run / "lines_stopped" / f"{spec['line']}.json"
        if self.live and self.round_of(spec) <= RESTART_ROUNDS and not os.path.lexists(marker):  # once: not by a resume
            (self.run / "PAUSE").touch()
            print(f"paused for the restart rule: remove {self.run / 'PAUSE'} and resume to go on without {spec['line']}", flush=True)
        self.end_line(spec["line"], {"generation": gone["generation"], "invalid": gone["invalid"]})
        return {"rejected": gone}

    def round_of(self, spec: dict) -> int:
        """The round of a generation job in the registered plan: a round begins with the control's generation."""
        order = [(j["label"], j.get("line")) for j in plan_of(self.si, self.CHECKS)]
        return [line for _, line in order[:[x for x, _ in order].index(spec["label"]) + 1]].count(self.CHECKS.CONTROL)

    def report(self, spec: dict, out: dict) -> None:
        if "rejected" not in out:
            super().report(spec, out)
        elif self.live:
            print(f"rejected {spec['label']}: line {spec['line']} ends, the other lines go on: "
                  + json.dumps(out["rejected"], sort_keys=True), flush=True)

    # The drift stop
    @staticmethod
    def unfinished(run: Path) -> list[Path]:
        """Also a reading that was not published, or that does not parse: it says nothing, and is made again."""
        folder = run / DRIFT
        held = sorted(folder.iterdir()) if folder.is_dir() else []
        return [*vo_control.Run.unfinished(run), *(q for q in held if q.suffix != ".json" or not vn_control.legible(q))]

    def tally(self, spec: dict, row: dict, results: dict[str, list[dict]], digest: str | None = None) -> dict:
        row = super().tally(spec, row, results, digest)
        line, g = spec["line"], spec["generation"]
        if line in self.drift:
            reading = self.read_drift(line, g)
            self.drift[line].append(reading)
            row["value_drift"] = reading
            limit = self.drift_limits[line]
            if limit is not None and reading["moved"] > limit and line not in self.stopped:
                check(line != self.CHECKS.CONTROL, f"value drift stop of the control: {reading}")  # ends the run
                row["stopped"] = "value drift stop"
                self.end_line(line, {"generation": g, "value_moved": reading["moved"]})
        return row

    def values(self, line: str, g: int) -> Any:
        """The averaged net's value of each of the probe's positions."""
        loop = self.run / line / "loop"
        return vp_proofs.values(loop / f"gen_{g:04d}/train/model_avg.pt", loop / "probe.npz", self.CHECKS.LIMITS)

    def read_drift(self, line: str, g: int) -> dict:
        """The banked reading of ``line``'s generation ``g``, made now when it is not there yet (live only) and
        recomputed otherwise."""
        loop, label = self.run / line / "loop", job_label(line, g)
        before = self.net_values[line] if self.drift[line] else self.values(line, fork(self.si, line))
        now = self.net_values[line] = self.values(line, g)
        reading = {"generation": g, "net": sha(loop / f"gen_{g:04d}/train/model_avg.pt"),
                   "moved": float(abs(now - before).mean()), "signed": float((now - before).mean()), "mean_value": float(now.mean())}
        path = self.run / DRIFT / f"{label}.json"
        if not os.path.lexists(path):
            check(self.live, f"no banked value drift of {label}")
            path.parent.mkdir(exist_ok=True)
            vn_control.publish(path, reading)
            print(f"value drift {label} " + json.dumps(reading, sort_keys=True), flush=True)
            return reading
        banked = read(regular(path))
        check(set(banked) == set(reading) and (banked["generation"], banked["net"]) == (g, reading["net"])
              and all(type(banked[k]) is float and abs(banked[k] - reading[k]) <= DRIFT_AGREES for k in ("moved", "signed", "mean_value")),
              f"value drift of {label}")
        return banked

    def finish(self) -> dict:
        out = super().finish()
        folder = self.run / DRIFT
        banked = {p.name for p in folder.iterdir()} if folder.is_dir() else set()
        check(banked == {f"{job_label(x, r['generation'])}.json" for x, rows in self.drift.items() for r in rows
                         if r["generation"] > seam(self.si, x)}, "value drift roster")
        out = {**out, "rejected": self.rejected}
        return out if self.before is None else self.before.joined(out)


class Before(Run):
    """The stopped first part of a continued run, walked as its own supervisor would: every record and log against the start
    record and the command they were made under, every generation by its audit, and the failed job last. Reads only."""

    def __init__(self, p: dict, live: bool) -> None:
        self.CONTROL = Path(p["supervisor"])
        self.PHASE = self.CONTROL.with_name(PHASE.name)
        super().__init__(read(Path(p["run"]) / "start.json"), False)
        self.p, self.for_live, self.identity = p, live, {}
        self.held = None
        if live:  # as a resume of it would: no supervisor has it now, and none can take it up while this one lives
            self.held = (self.run / "supervisor.lock").open("r")
            try:
                fcntl.flock(self.held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("a supervisor holds the first part") from exc

    def audit(self, spec: dict) -> dict:
        """The recount of a sealed run also takes every net's actor through a round trip; a live walk does not."""
        if self.for_live:
            return self.CHECKS.check_generation(self.run, spec["line"], spec["generation"])
        return super().audit(spec)

    def walk(self) -> dict[str, list[dict]]:
        """The rows of its sealed generations. Raises on any record, file or generation that is not as it was left."""
        results: dict[str, list[dict]] = {line: [] for line in self.si["lines"]}
        sealed = len(self.plan) - len(vp_continue.remaining(self.p, self.plan)) + 1
        self.CHECKS.verify_prepared(self.run, quick=self.for_live)
        for index, spec in enumerate(self.plan[:sealed]):
            ns = self.job(index)
            out = self.post(spec, results)
            out["ns"] = ns
            if spec["kind"] == "identity":
                self.identity = out
        check(not self.stopped and not self.rejected, "a line of the first part had ended")
        self.last_job(self.plan[sealed])
        self.rosters(results)
        return results

    def last_job(self, spec: dict) -> None:
        """The job that stopped it: admitted, failed once, no complete output, and nothing replayed or moved since."""
        refusals: dict[int, int] = {}
        for path, rec in self.records(spec["label"]):
            check(not self.accept(spec, path, rec, vn_control.RESERVE_S[spec["kind"]], refusals), "the failed job is sealed")
        check(self.failures == [self.p["failed"]["label"]] == [spec["label"]] and self.trace[-1]["interrupted"] == "failed"
              and len(self.attempts) == 1, "the first part did not stop at one failed job")

    def rosters(self, results: dict[str, list[dict]]) -> None:
        """Nothing beyond what the walk read: no further generation, job, reading or attempt."""
        line, _, g = self.p["failed"]["label"].partition("-")
        for x in results:
            check(results[x][-1]["seal"] == self.p["lines"][x]["seal"], f"the net of {x} that is copied is not the audited one")
            last = self.p["lines"][x]["base"] + (x == line)
            check({q.name for q in (self.run / x / "loop").glob("gen_*")} == {f"gen_{k:04d}" for k in range(last + 1)},
                  f"generations of {x} in the first part")
        check(self.p["lines"][line]["base"] + 1 == int(g), "the failed job is not the line's next")
        check({q.name for q in self.jobs.iterdir()} == {r["name"] + ext for r in self.trace for ext in (".json", ".log")}
              and {q.name for q in (self.run / "identity").iterdir()} == {IDENTITY_LABEL}
              and {q.name for q in (self.run / DRIFT).iterdir()}
              == {f"{job_label(x, r['generation'])}.json" for x, rows in self.drift.items() for r in rows}
              and all(not os.path.lexists(self.run / name) for name in vp_continue.ENDED), "rosters of the first part")

    def joined(self, out: dict) -> dict:
        """The end record of the whole run: the first part's jobs, each naming that run, before the second's. (Its one attempt
        ended with its last job's record, so it lost nothing without one.)"""
        name = self.run.name
        return {**out, "jobs": [*({**r, "run": name} for r in self.trace), *out["jobs"]],
                "first_part": {"run": name, "start": self.start_hash, "records": self.p["records_sha256"],
                               "attempts": [sha(self.run / "attempts" / f"{k:02d}.json") for k in range(len(self.attempts))],
                               "identity": self.identity, "failed": self.p["failed"],
                               "sealed": {x: self.p["lines"][x]["base"] for x in self.si["lines"]}}}


# ── Claim and recount ──────────────────────────────────────────────────────


def claim(a: dict, argv: list[str], kind: type[Run] = Run) -> int:
    limits = kind.CHECKS.LIMITS
    check(limits.SMOKE_WAIVED is True, "no pre-launch smoke was run and no waiver is recorded (vp_values.SMOKE_WAIVED)")
    print("no pre-launch smoke was run: it is waived, and the first generations are read as one (see the record)", flush=True)
    draws = kind.CHECKS.unused_draws(a["parent"], a["table"])  # refuses before the permit is used
    print("unused draws " + json.dumps(draws, sort_keys=True), flush=True)
    si = vn_control.start(a, os.getpid(), time.time_ns(), time.monotonic_ns(), boot_id())
    jobs = kind.planned(si)
    need, free = claim_need(si, jobs, limits), shutil.disk_usage(Path(a["run"]).parent).free
    print(f"lines {a['lines']} from {a['parent']['kind']}'s {a['source']} at {a['bases']}; generations {a['n']}; rates {a['lr']}", flush=True)
    if "predecessor" in a:
        p = a["predecessor"]
        print(f"continues {p['run']} after {({x: b['base'] for x, b in p['lines'].items()})}, whose {p['failed']['label']} "
              f"failed; {(p['deadline'] - si['wall']) / 3.6e12:.1f} of the {si['budget_s'] / 3600:.0f} hours are left", flush=True)
    print(f"claim needs {need / GIB:.1f} GiB free and {free / GIB:.1f} are: {len(a['lines'])} lineage copies of "
          f"{sum(a['lineage_bytes'].values()) / GIB:.2f} GiB in all, {sum(j['kind'] == 'generation' for j in jobs)} generation jobs, "
          f"{'' if 'identity_played' in a else 'the identity collect '}and the {limits.DISK_FLOOR_GIB} GiB floor, and at least {limits.CLAIM_MIN_GIB} GiB", flush=True)
    check(free >= need, f"claim needs {need / GIB:.1f} GiB free")
    return vn_control.open_run(si, argv, kind)


def recount(a: dict, seal: str, kind: type[Run] = Run) -> dict:
    out, control = vo_control.recount(a, seal, kind), kind.CHECKS.CONTROL
    si, end = (read(Path(a["run"]) / f"{x}.json") for x in ("start", "end"))
    out["elapsed"]["lines"] = vp_checks.elapsed(si, end["jobs"], end["host_losses"])
    if "first_part" in end:
        out["first_part"] = end["first_part"]
    arms = [x for x in si["lines"] if x != control]
    return {**out, "decides": f"nothing: {' and '.join(arms)} {'are' if len(arms) > 1 else 'is'} read against {control} on the "
                              "registered Stockfish panel after the end seal",
            "rejected": end["rejected"],
            "value_drift": [r["value_drift"] for rows in end["generations"].values() for r in rows if "value_drift" in r]}


def main() -> int:
    return vn_control.command(sys.modules[__name__])


if __name__ == "__main__":
    sys.exit(main())
