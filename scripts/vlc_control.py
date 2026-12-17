"""CPU supervisor and deterministic recount for VLC: three Q247 lines M, L and W.

M is lr 2.5e-4 with w_wdl 0.25, L lr 1e-4, W w_wdl 0.1. Schedule, fixed at the claim: the identity
collect I, then M248, L248, W248, ... M271, L271, W271, then 128 match cells (fewer if L or W hit
their false-resignation stop), then the calibration job C. Commands (absolute paths, CPython 3.13
with CPU-only PyTorch):

    run     --permit P --sha256 S                       single use: claims the run and starts it
    resume  --permit P --sha256 S --start-sha256 T      after a host stop or a deliberate pause
    verify  --permit P --sha256 S --end-sha256 E        offline; the only deciding command

Exit 0 is the end seal. Exit 75 is a resumable stop: marker, signal, disk or memory floor, clock jump, GPU
gate refusals for 30 minutes, or a child that failed after admission and left no complete output (the second
failure of one job and the fourth in the run are terminal). Exit 13 is a terminal stop (stopped.json): budget,
a failure cap, a complete output left by a failed child, a generation the child's own check rejected
(exit 12 and invalid.json) or that fails the supervisor's checks, an invalid cell or calibration, M's
false-resignation stop, the identity check. A resume seals a job whose child finished (completion file
present) before its record was written, if its full checks pass, and otherwise moves the unfinished job
aside and replays it. Nothing is deleted.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_anti_engine.utils.child_group import stop_child_group
from scripts import tied_control as tc
from scripts import vlc_calibration, vlc_checks, vlc_matches
from scripts.head_timing_collect import ACTOR_SHA
from scripts.tied_prepare import check, read, regular, sha, write
from scripts.vlc_checks import BASE, EXIT_INVALID, INVALID, LINES, LR, MULT, N, SOURCE, W_WDL, WEIGHTINGS

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "scripts/vlc_control.py"
PHASE = ROOT / "scripts/rl_vlc_phase.py"
MATCH = ROOT / "scripts/bt4_node_odds_match.py"
NS = 10**9
GIB = 2**30
TOOL, TAG = "rl_vlc_phase", "VLC"
ROSTER = {"run", "bank", "revision", "native", "gpu_python", "weighting", "weighting_evidence", "vsc"}

# Wall-time budget from the claim. Estimate about 12.5 h of GPU jobs (see the record).
BUDGET_S = 21 * 3600
RESERVE_S = {"identity": 900, "generation": 1200, "cell": 600, "calibration": 900}

# Disk, from VTP-20261216's real sizes: a generation 590 MiB, 64 cells 34 MiB, VSC's collect
# 232 MiB, one copy of Q247's retained lineage 3.8 GiB (L and W hard-link M's copy).
JOB_BYTES = {"identity": 300 * 2**20, "generation": 640 * 2**20, "cell": 2 * 2**20, "calibration": 64 * 2**20}
PREPARE_BYTES = 4 * GIB
RUN_FLOOR = 10 * GIB  # must remain after every projected write, checked at each dispatch
CHILD_FLOOR = 8 * GIB  # checked while a child runs
MEMORY_KIB = 20 * 2**20

# Pre-entry identity: VSC's first pair, heads-only mode, at the new pin.
VSC_NAME = "VSC-20261216"
VSC_REVISION = "99310635fb4ce6e73e19d3a880f5e58fa61095bf"
VSC_END = "c1b5bbb1325c103eeeae4b1b53fd040b55a130a432fbfa3c683732c881213de9"
IDENTITY_INDEX = 2
IDENTITY_LABEL = "0_2_T"
IDENTITY_FIELDS = (
    "seed", "checkpoint_sha256", "openings_sha256", "openings_seed", "worker_seeds", "games", "rows", "plies",
    "shards", "starts_sha256", "games_sha256", "content_sha256", "identity",
)

EXIT_PAUSED, EXIT_STOPPED = 75, 13
# A child that fails after admission is a resumable stop. Reaching either count is terminal.
MAX_JOB_FAILURES, MAX_RUN_FAILURES = 2, 4
RESUMABLE = ("signal", "clock", "marker", "disk", "failed")
RECORD = re.compile(r"^(?P<label>.+)_a(?P<k>\d{2})_(?P<i>\d+)\.(?P<ext>json|log)$")
# A gate refusal (clean exit 8) does no GPU work. Retry 20 s apart three times, then every 60 s; after 30 min of
# refusals in one attempt, stop resumably (exit 75). Any number of clean refusals replays.
REFUSAL_WAIT_S = 1800
REFUSAL_FAST = 3
# Files only a finished (or self-rejected) child writes at the top of its output. Collect's per-process
# done.json lives deeper, inside collect/, and is not one of them.
FINISHED_NAMES = re.compile(r"^(phase\.json|done\.json|invalid\.json|summary_.+\.json)$")


class Interrupted(Exception):
    """A resumable stop: marker, signal, disk or memory floor, clock discontinuity, or a child that failed after
    admission (within the failure caps)."""


class Stopped(Exception):
    """A terminal stop. The run has no verdict."""


# ── Registration ───────────────────────────────────────────────────────────


def plan() -> list[dict]:
    """Every job in order, for no stopped line. The walk skips a stopped line's later generations and cells."""
    jobs: list[dict] = [{"label": "I", "kind": "identity"}]
    for g in range(BASE + 1, BASE + N + 1):
        jobs.extend({"label": f"{line}{g}", "kind": "generation", "line": line, "generation": g} for line in LINES)
    jobs.extend({"kind": "cell", **row} for row in vlc_matches.plan())
    jobs.append({"label": "C", "kind": "calibration"})
    return jobs


def calibration_finals(lines: list[str]) -> dict[str, list[int]]:
    check(bool(lines) and lines[0] == "M" and lines == [x for x in LINES if x in lines], "calibration lines")
    return {line: list(range(BASE + N - 3, BASE + N + 1)) for line in lines}


def projected_bytes(jobs: list[dict], prepared: bool) -> int:
    return sum(JOB_BYTES[j["kind"]] for j in jobs) + (0 if prepared else PREPARE_BYTES)


def identity_dest(run: Path) -> Path:
    return run / "identity" / IDENTITY_LABEL


def completion_file(spec: dict) -> str:
    """The file, relative to a job's output, that only a finished child writes."""
    if spec["kind"] == "identity":
        return "gen_0001/collect/manifest.json"
    if spec["kind"] == "generation":
        return "phase.json"
    if spec["kind"] == "calibration":
        return vlc_calibration.DONE
    return f"summary_{spec['label']}.json"


def job_dest(run: Path, spec: dict) -> Path:
    if spec["kind"] == "identity":
        return identity_dest(run)
    if spec["kind"] == "generation":
        return run / spec["line"] / "loop" / f"gen_{spec['generation']:04d}"
    if spec["kind"] == "calibration":
        return run / "calibration"
    return run / "cells" / spec["label"]


def own_gate(spec: dict) -> bool:
    """Children that gate themselves as rl_vlc_phase (VLC markers); cells gate as bt4_node_odds_match."""
    return spec["kind"] != "cell"


def finished_files(path: Path) -> list[str]:
    """Completion or validity files in an aside item, whatever its recorded cause: an aside copy must never
    hold a finished job. Checks the item's top level, an identity collect, and a line's own generations."""
    if not path.is_dir() or path.is_symlink():
        return [path.name] if FINISHED_NAMES.match(path.name) else []
    found = [q.name for q in path.iterdir() if FINISHED_NAMES.match(q.name)]
    found += [str(q.relative_to(path)) for q in path.glob("gen_0001/collect/manifest.json")]
    found += [str(q.relative_to(path)) for q in path.glob("loop/gen_*/phase.json")]
    return found


def stopped_lines(run: Path) -> dict[str, int]:
    """L or W lines ended by their false-resignation stop, as the live supervisor recorded them."""
    folder = run / "lines_stopped"
    out: dict[str, int] = {}
    if folder.is_dir():
        for p in sorted(folder.iterdir()):
            check(p.suffix == ".json" and p.stem in ("L", "W"), "stopped-line roster")
            out[p.stem] = int(read(regular(p))["generation"])
    return out


def finished_before_stop(rec: dict) -> bool:
    """A child stopped by the supervisor after it had already written its completion file."""
    return rec.get("complete") is True and rec["interrupted"] not in (None, "failed")


def sealed(rec: dict) -> bool:
    return rec["code"] == 0 or rec.get("recovered") is not None or finished_before_stop(rec)


def finished_output(run: Path, spec: dict) -> bool:
    """The child got as far as its completion file, or its own validity rejection."""
    d = job_dest(run, spec)
    return os.path.lexists(d / completion_file(spec)) or (spec["kind"] == "generation" and os.path.lexists(d / INVALID))


def admitted(log: str, phase: bool) -> bool:
    """The child passed its own fresh gate (and, for a generation child, said so once)."""
    try:
        tc.admission(log, phase, 0, TOOL, TAG)
    except ValueError:
        return False
    return True


def boot_id() -> str:
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def canonical(action: str, permit: str, pin: str, start_sha: str | None = None) -> list[str]:
    tail: list[str] = [] if start_sha is None else ["--start-sha256", start_sha]
    return ["-IB", str(CONTROL), action, "--permit", permit, "--sha256", pin, *tail]


def authorization(permit: Path, pin: str) -> dict:
    check(permit.is_absolute() and sha(permit) == pin, "external permit digest")
    a = read(permit)
    check(set(a) == ROSTER, "permit fields")
    tc.source(a)
    bank, run, vsc = Path(a["bank"]), Path(a["run"]), Path(a["vsc"])
    check(
        bank.resolve(strict=True) == bank
        and run.parent.resolve(strict=True) == run.parent
        and not run.is_relative_to(bank)
        and not run.is_relative_to(ROOT)
        and re.fullmatch(r"VLC-\d{8}", run.name) is not None,
        "private run path",
    )
    check(type(a["weighting"]) is str and a["weighting"] in WEIGHTINGS, "unregistered weighting")
    ev = a["weighting_evidence"]
    check(isinstance(ev, dict) and set(ev) == {"file", "sha256"}, "weighting evidence fields")
    evidence = Path(str(ev["file"]))
    check(evidence.is_absolute() and sha(evidence) == ev["sha256"], "weighting evidence")
    check(
        vsc.resolve(strict=True) == vsc
        and vsc.name == VSC_NAME
        and not vsc.is_relative_to(run)
        and sha(vsc / "end.json") == VSC_END,
        "VSC evidence",
    )
    c, _ = vlc_checks.q247(bank)
    opening = c["inputs"]["train_openings"]
    return dict(
        **a,
        permit=str(permit),
        pin=pin,
        base=BASE,
        source=SOURCE,
        N=N,
        lr=dict(LR),
        mult=MULT,
        w_wdl=dict(W_WDL),
        budget_s=BUDGET_S,
        stop_all=str(bank / "STOP_ALL"),
        pause=str(bank / SOURCE / "loop/PAUSE"),
        train_jsonl=opening["path"],
        train_sha256=opening["sha256"],
        syzygy=c["config"]["settings"]["syzygy"],
        rungs=dict(vlc_matches.RUNGS),
    )


def start(a: dict, pid: int, wall: int, mono: int, boot: str) -> dict:
    return dict(**a, pid=pid, wall=wall, mono=mono, boot=boot, deadline=wall + BUDGET_S * NS)


# ── Stop conditions ────────────────────────────────────────────────────────

_signals: list[int] = []


def interrupted(signum: int, _frame: object) -> None:
    _signals.append(signum)


def markers(si: dict) -> list[Path]:
    run, bank = Path(si["run"]), Path(si["bank"])
    loops = [run, *(run / line / "loop" for line in LINES), bank / SOURCE / "loop"]
    return [Path(si["stop_all"]), Path(si["pause"]), *(p / m for p in loops for m in ("STOP", "PAUSE"))]


def boundary(si: dict, att: dict, wall: int, mono: int, reserve: int = 0) -> str | None:
    """Clock continuity within one attempt, then the budget from the claim."""
    elapsed = mono - att["mono"]
    if elapsed < 0 or abs(wall - att["wall"] - elapsed) > 3 * NS:
        return "clock"
    if max(att["wall"] + elapsed, wall) + reserve * NS >= si["deadline"]:
        return "budget"
    return None


def stop_reason(si: dict, att: dict, reserve: int = 0, dispatch_bytes: int | None = None) -> str | None:
    if _signals:
        return "signal"
    reason = boundary(si, att, time.time_ns(), time.monotonic_ns(), reserve)
    if reason:
        return reason
    if any(os.path.lexists(p) for p in markers(si)):
        return "marker"
    free = shutil.disk_usage(si["run"]).free
    if dispatch_bytes is None:
        return "disk" if free <= CHILD_FLOOR else None
    if free < dispatch_bytes + RUN_FLOOR:
        return "disk"
    mem = next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
    return "memory" if int(mem.split()[1]) < MEMORY_KIB else None


def halt(reason: str) -> None:
    if reason == "budget":
        raise Stopped("budget")
    raise Interrupted(reason)


# ── Attempts ───────────────────────────────────────────────────────────────


def attempts(run: Path) -> list[dict]:
    folder = run / "attempts"
    found = sorted(folder.iterdir())
    out = []
    for k, p in enumerate(found):
        check(p.name == f"{k:02d}.json", "attempt roster")
        out.append(read(regular(p)))
    return out


def current_attempt(run: Path) -> dict:
    found = attempts(run)
    check(bool(found), "no attempt")
    return found[-1]


def check_attempts(si: dict, found: list[dict], start_hash: str) -> None:
    run = Path(si["run"])
    check(bool(found), "no attempt")
    for k, att in enumerate(found):
        expected = canonical("run" if k == 0 else "resume", si["permit"], si["pin"], None if k == 0 else start_hash)
        check(
            att["k"] == k
            and att["start"] == start_hash
            and att["argv"] == expected
            and type(att["pid"]) is int
            and att["pid"] > 1,
            "attempt record",
        )
        for item in att["aside"]:
            held = run / "aside" / f"{k:02d}" / item
            check(os.path.lexists(held), "aside item missing")
            check(not finished_files(held), f"aside copy holds a finished job: {item}")
        if k == 0:
            check(
                att["aside"] == []
                and (att["pid"], att["wall"], att["mono"], att["boot"]) == (si["pid"], si["wall"], si["mono"], si["boot"]),
                "claim attempt",
            )
        else:
            check(att["wall"] > found[k - 1]["wall"], "attempt order")
    aside = run / "aside"
    check({p.name for p in aside.iterdir()} <= {f"{k:02d}" for k in range(len(found))}, "aside roster")


def require_parent(run: Path, label: str) -> None:
    """Called by every GPU child: started by this attempt's supervisor for this exact request."""
    si = read(run / "start.json")
    att = current_attempt(run)
    parent = os.getppid()
    check(att["pid"] == parent > 1 and run == Path(si["run"]), "wrong supervisor")
    args = Path(f"/proc/{parent}/cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    check(args[1:] == att["argv"] and sha(Path(si["permit"])) == si["pin"], "unapproved supervisor")
    request = read(run / "active.json")
    check(
        request["argv"] == sys.orig_argv
        and request["label"] == label
        and request["attempt"] == att["k"]
        and request["start"] == sha(run / "start.json")
        and not os.path.lexists(run / "end.json")
        and not os.path.lexists(run / "stopped.json"),
        "not active job",
    )
    reason = stop_reason(si, att)
    check(reason is None, f"stop: {reason}")


# ── The schedule ───────────────────────────────────────────────────────────


def identity_compare(si: dict) -> dict:
    """VSC's pair-2 heads-only collect, repeated at this pin. Any difference stops entry."""
    from scripts import head_timing_collect as h

    bank = Path(si["bank"])
    new = h.check(bank, identity_dest(Path(si["run"])), IDENTITY_INDEX, True, si["revision"])
    old = h.check(bank, Path(si["vsc"]) / IDENTITY_LABEL, IDENTITY_INDEX, True, VSC_REVISION)
    differences = [k for k in IDENTITY_FIELDS if new[k] != old[k]]
    return {
        "same": not differences,
        "differences": differences,
        "new": {k: new[k] for k in IDENTITY_FIELDS},
        "vsc": {k: old[k] for k in IDENTITY_FIELDS},
    }


class Run:
    """Record and replay the fixed schedule. Only live mode starts children or writes."""

    def __init__(self, si: dict, live: bool) -> None:
        self.si = si
        self.run, self.bank = Path(si["run"]), Path(si["bank"])
        self.live = live
        self.start_hash = sha(self.run / "start.json")
        self.jobs = self.run / "jobs"
        self.attempts = attempts(self.run)
        check_attempts(si, self.attempts, self.start_hash)
        self.att = self.attempts[-1]
        self.clock: dict[int, int] = {}
        self.closed = -1
        self.trace: list[dict] = []
        self.failures: list[str] = []  # labels of accepted failed-after-admission records, in order
        self.stopped: dict[str, int] = {}  # L or W -> the generation whose false-resignation stop ended it
        self.plan = plan()

    # requests
    def active_lines(self) -> list[str]:
        return [x for x in LINES if x not in self.stopped]

    def argv(self, spec: dict) -> list[str]:
        py, run = self.si["gpu_python"], str(self.run)
        if spec["kind"] == "identity":
            return [py, "-IBu", str(PHASE), "identity", "--run", run, "--start-sha", self.start_hash]
        if spec["kind"] == "generation":
            return [py, "-IBu", str(PHASE), "generation", "--run", run, "--start-sha", self.start_hash,
                    "--line", spec["line"], "--generation", str(spec["generation"])]
        if spec["kind"] == "calibration":
            return [py, "-IBu", str(PHASE), "calibration", "--run", run, "--start-sha", self.start_hash,
                    "--lines", ",".join(self.active_lines())]
        row = {k: v for k, v in spec.items() if k != "kind"}
        return [py, "-Bsu", str(MATCH), *vlc_matches.argv(self.run, self.bank, self.si, row)]

    def dest(self, spec: dict) -> Path:
        return job_dest(self.run, spec)

    def request(self, spec: dict, k: int) -> dict:
        prepared = None if spec["kind"] == "identity" else sha(self.run / "prepared.json")
        return {"label": spec["label"], "argv": self.argv(spec), "start": self.start_hash, "attempt": k,
                "prepared": prepared}

    def records(self, label: str) -> list[tuple[Path, dict]]:
        found = []
        for p in self.jobs.glob(f"{glob_escape(label)}_a*_*.json"):
            m = RECORD.match(p.name)
            if m and m["label"] == label:
                found.append(((int(m["k"]), int(m["i"])), p))
        found.sort()
        return [(p, read(regular(p))) for _, p in found]

    # execution
    def launch(self, request: dict, log: Path, kind: str, reserve: int, remaining: int) -> dict:
        active = self.run / "active.json"
        reason = stop_reason(self.si, self.att, reserve, remaining)
        if reason:
            halt(reason)
        write(active, request)
        env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        stop = None
        with log.open("xb") as f:
            wall, begin = time.time_ns(), time.monotonic_ns()
            child = subprocess.Popen(request["argv"], start_new_session=True, env=env,
                                     cwd=self.run if kind != "cell" else ROOT, stdin=subprocess.DEVNULL,
                                     stdout=f, stderr=subprocess.STDOUT)
            try:
                while child.poll() is None:
                    stop = stop_reason(self.si, self.att, 20)
                    if stop:
                        break
                    time.sleep(0.25)
            finally:
                stop_child_group(child)
            end, done = time.monotonic_ns(), time.time_ns()
            code = child.returncode
        if code in (0, 8):
            # The child's own exit decides: a success stands, and a refusal stays a refusal even when a stop
            # arrived in the same poll; the next dispatch sees that stop and halts before any launch.
            stop = None
        elif stop is None:
            stop = stop_reason(self.si, self.att)  # a signal or marker that arrived with the child's exit
        check(read(active) == request, "active request changed")
        active.unlink()
        return {"request": request, "wall": wall, "begin": begin, "end": end, "done": done, "code": code,
                "log": sha(log), "interrupted": stop, "attempt": request["attempt"]}

    def classify(self, spec: dict, rec: dict, log_text: str) -> None:
        """Mark a just-finished launch before its record is written. Validity rejections are terminal."""
        dest = self.dest(spec)
        if rec["code"] in (0, 8):
            return
        if rec["interrupted"] is not None:
            if os.path.lexists(dest / completion_file(spec)):
                rec["complete"] = True  # killed after finishing: never replayed, never sealed from a kill
            return
        if not admitted(log_text, own_gate(spec)):
            return  # no fresh admission: accept() refuses it, a terminal failed child
        if spec["kind"] == "generation" and (rec["code"] == EXIT_INVALID or os.path.lexists(dest / INVALID)):
            rec["invalid"] = True
            return
        rec.update(interrupted="failed", output=os.path.lexists(dest),
                   complete=os.path.lexists(dest / completion_file(spec)))

    def job(self, index: int) -> int | None:
        spec = self.plan[index]
        label, kind = spec["label"], spec["kind"]
        reserve = RESERVE_S[kind]
        refusals: dict[int, int] = {}
        for path, rec in self.records(label):
            if self.accept(spec, path, rec, reserve, refusals):
                return job_ns(rec)
        if not self.live:
            raise ValueError(f"unsealed job {label}")
        k = self.att["k"]
        check(k > self.closed, "attempt already interrupted")
        dest = self.dest(spec)
        if spec["kind"] == "generation" and os.path.lexists(dest / INVALID):
            raise Stopped(f"{label}: the child's own check rejected the generation (invalid.json)")
        if os.path.lexists(dest / completion_file(spec)):
            path, rec = self.recover(spec)
            try:
                check(self.accept(spec, path, rec, reserve, refusals), "recovered record")
            except ValueError as exc:
                raise Stopped(f"{label}: completed output cannot be sealed: {exc}") from exc
            return job_ns(rec)
        remaining = projected_bytes(self.plan[index:], (self.run / "prepared.json").exists())
        first: int | None = None
        while True:
            check(not os.path.lexists(dest), "occupied output")
            tc.source(self.si)
            check(sha(self.run / "start.json") == self.start_hash, "changed claim")
            name = f"{label}_a{k:02d}_{refusals.get(k, 0)}"
            path, log = self.jobs / (name + ".json"), self.jobs / (name + ".log")
            rec = self.launch(self.request(spec, k), log, kind, reserve, remaining)
            self.classify(spec, rec, log.read_text())
            write(path, rec)
            if rec.get("invalid"):
                raise Stopped(f"{label}: the child's own check rejected the generation (exit {rec['code']})")
            if rec["interrupted"] == "failed":
                self.failed(spec, rec)
            if rec["interrupted"] and not finished_before_stop(rec):
                halt(rec["interrupted"])
            try:
                if self.accept(spec, path, rec, reserve, refusals):
                    return job_ns(rec)
            except ValueError as exc:
                raise Stopped(f"{label}: {exc}") from exc
            first = rec["begin"] if first is None else first
            n = refusals[k]
            pause = 20 if n <= REFUSAL_FAST else 60
            if time.monotonic_ns() + pause * NS - first > REFUSAL_WAIT_S * NS:
                raise Interrupted(f"{label}: GPU gate refused {n} times over 30 min; resume retries the job")
            time.sleep(pause)

    def recover(self, spec: dict) -> tuple[Path, dict]:
        """Seal-from-evidence of a job whose child finished but whose record was never written (host or
        supervisor loss). The launch log is the evidence; elapsed time comes from file times and is marked."""
        label, cur = spec["label"], self.att["k"]
        logs = []
        for p in self.jobs.glob(f"{glob_escape(label)}_a*_*.log"):
            m = RECORD.match(p.name)
            if m and m["label"] == label and not p.with_suffix(".json").exists():
                logs.append((int(m["k"]), int(m["i"]), p))
        if len(logs) != 1:
            raise Stopped(f"{label}: completed output without exactly one unrecorded launch log ({len(logs)})")
        k, i, log = logs[0]
        if not k < cur:
            raise Stopped(f"{label}: completed output from the current attempt")
        request = self.request(spec, k)
        held = self.run / "aside" / f"{cur:02d}" / "active.json"
        begin = None
        if "active.json" in self.att["aside"]:
            if read(held) != request:
                raise Stopped(f"{label}: the open request does not match the completed job")
            begin = os.stat(held).st_mtime_ns
        end = os.stat(log).st_mtime_ns
        rec = {"request": request, "attempt": k, "code": None, "log": sha(log), "interrupted": None,
               "wall": begin, "begin": None, "end": None, "done": end,
               "recovered": {"by_attempt": cur, "begin_wall": begin, "end_wall": end,
                             "timing": ("open request mtime to launch log mtime" if begin is not None
                                        else "launch log mtime only; start unknown")}}
        path = self.jobs / f"{label}_a{k:02d}_{i}.json"
        write(path, rec)
        return path, rec

    def failed(self, spec: dict, rec: dict) -> None:
        """After a failed-after-admission record: terminal on a complete output or a reached cap, else resumable.

        A failed job yields no accepted score, so replaying it is result-blind. A complete output would be a
        second draw of the same job, so it is never replayed."""
        label = spec["label"]
        if rec["complete"]:
            raise Stopped(f"{label}: failed child left a complete output; no replay")
        failures = [*self.failures, label]
        if failures.count(label) >= MAX_JOB_FAILURES or len(failures) >= MAX_RUN_FAILURES:
            raise Stopped(f"{label}: failure cap ({failures.count(label)} for the job, {len(failures)} in the run)")
        raise Interrupted(f"failed child in {label} (exit {rec['code']}); resume replays it from its start")

    def accept(self, spec: dict, path: Path, rec: dict, reserve: int, refusals: dict[int, int]) -> bool:
        """Validate one record in order. True for the job's success, False for a refusal or interruption."""
        k = rec["attempt"]
        check(0 <= k < len(self.attempts) and k > self.closed, "record outside its attempt")
        check(rec["request"] == self.request(spec, k), "unexpected launch")
        log = path.with_suffix(".log")
        check(rec["log"] == sha(log), "log changed")
        retry = refusals.get(k, 0)
        check(path.name == f"{spec['label']}_a{k:02d}_{retry}.json", "record order")
        check(not rec.get("invalid"), "terminal record")
        if rec.get("recovered") is not None:
            return self.accept_recovered(spec, path, rec, log, k)
        att = self.attempts[k]
        last = self.clock[k] if k in self.clock else int(att["mono"])
        check(last + (20 * NS if retry else 0) <= rec["begin"] < rec["end"], "job order")
        check(k + 1 == len(self.attempts) or rec["done"] < self.attempts[k + 1]["wall"], "record after next attempt")
        self.clock[k] = rec["end"]
        entry = {"name": path.stem, "sha": sha(path), "code": rec["code"], "ns": rec["end"] - rec["begin"],
                 "attempt": k, "interrupted": rec["interrupted"], "recovered": None,
                 "wait_ns": rec["begin"] - last if retry else 0}
        if finished_before_stop(rec):
            # The stop reached a child that had already finished: its output is sealed after the same full
            # checks as any other (post), never replayed. The stop itself halts the next dispatch.
            check(rec["interrupted"] in RESUMABLE and rec["code"] not in (0, 8)
                  and admitted(log.read_text(), own_gate(spec))
                  and os.path.lexists(self.dest(spec) / completion_file(spec)), "finished-before-stop record")
            entry["recovered"] = "child finished before the stop; sealed from its output"
            self.trace.append(entry)
            return True
        if rec["interrupted"] == "failed":
            self.check_failure(spec, rec, log, k)
        if rec["interrupted"] is not None:
            check(rec["interrupted"] in RESUMABLE and rec["code"] not in (0, 8), "interruption record")
            self.closed = k
            self.trace.append(entry)
            return False
        check(boundary(self.si, att, rec["wall"], rec["begin"], reserve) is None
              and boundary(self.si, att, rec["done"], rec["end"]) is None, "clock or budget")
        tc.admission(log.read_text(), own_gate(spec), rec["code"], TOOL, TAG)
        self.trace.append(entry)
        if rec["code"] == 0:
            return True
        refusals[k] = retry + 1
        return False

    def accept_recovered(self, spec: dict, path: Path, rec: dict, log: Path, k: int) -> bool:
        r = rec["recovered"]
        by = r["by_attempt"]
        check(type(by) is int and k < by < len(self.attempts), "recovery attempt")
        check(admitted(log.read_text(), own_gate(spec)), "recovered job without a fresh admission")
        check(os.path.lexists(self.dest(spec) / completion_file(spec)), "recovered job without its completion file")
        end, begin = r["end_wall"], r["begin_wall"]
        check(end == rec["done"] == os.stat(log).st_mtime_ns and end < self.attempts[by]["wall"]
              and end <= self.si["deadline"], "recovered end time")
        held = self.run / "aside" / f"{by:02d}" / "active.json"
        if "active.json" in self.attempts[by]["aside"]:
            check(read(held) == rec["request"] and begin == rec["wall"] == os.stat(held).st_mtime_ns
                  and self.attempts[k]["wall"] <= begin <= end, "recovered start time")
        else:
            check(begin is None and rec["wall"] is None, "recovered start time")
        self.closed = k
        self.trace.append({"name": path.stem, "sha": sha(path), "code": None,
                           "ns": None if begin is None else end - begin, "attempt": k, "interrupted": None,
                           "recovered": r["timing"], "wait_ns": 0})
        return True

    def check_failure(self, spec: dict, rec: dict, log: Path, k: int) -> None:
        """A replayed failure: admitted, incomplete, within the caps, and its partial output moved aside."""
        label = spec["label"]
        check(admitted(log.read_text(), own_gate(spec)), "failure without a fresh admission")
        check(rec["complete"] is False and type(rec["output"]) is bool, "failed child left a complete output")
        self.failures.append(label)
        check(self.failures.count(label) < MAX_JOB_FAILURES and len(self.failures) < MAX_RUN_FAILURES,
              "failure cap")
        if k + 1 < len(self.attempts):
            rel = str(self.dest(spec).relative_to(self.run))
            moved = self.attempts[k + 1]["aside"]
            check(rec["output"] == (rel in moved), "failed output not moved aside")
            aside = self.run / "aside" / f"{k + 1:02d}" / rel
            check(not rec["output"] or not os.path.lexists(aside / completion_file(spec)),
                  "replayed a complete output")

    def prepared(self) -> dict:
        if self.live and not (self.run / "prepared.json").exists():
            reason = stop_reason(self.si, self.att, RESERVE_S["generation"], projected_bytes(self.plan[1:], False))
            if reason:
                halt(reason)

            def ready() -> None:
                stop = stop_reason(self.si, self.att, RESERVE_S["generation"])
                if stop:
                    halt(stop)

            vlc_checks.prepare(self.run, self.bank, ready)
        return vlc_checks.verify_prepared(self.run, self.bank)

    def calibration(self) -> dict:
        finals = calibration_finals(self.active_lines())
        folder = self.dest({"kind": "calibration"})
        done = read(folder / vlc_calibration.DONE)
        expected = {name: (ACTOR_SHA if name.startswith("Q") else
                           read(path.parent / "manifest.json")["outputs"]["model_avg"]["sha256"])
                    for name, path in vlc_calibration.models(self.run, self.bank, finals).items()}
        check(done["models"] == expected and done["sources"] == [str(p) for p in vlc_calibration.sources(
            self.run, finals)], "calibration inputs")
        check({p.name for p in folder.iterdir()} == {vlc_calibration.DONE, vlc_calibration.LOGITS},
              "calibration outputs")
        return vlc_calibration.report(folder, finals)

    def post(self, spec: dict, results: dict) -> dict:
        """Validity after a sealed job. In live mode any failure is terminal."""
        try:
            if spec["kind"] == "identity":
                out = identity_compare(self.si)
                check(out["same"], "identity differs from VSC: " + ",".join(out["differences"]))
                return out
            if spec["kind"] == "generation":
                line, g = spec["line"], spec["generation"]
                row = vlc_checks.check_generation(self.run, self.bank, line, g)
                if not self.live:
                    tc.verify_actor(self.dest(spec), g, None, self.bank / SOURCE / f"loop/gen_{BASE:04d}")
                row.update(generation=g, seal=sha(self.dest(spec) / "phase.json"))
                results[line].append(row)
                try:
                    row["wilson_lower"] = tc.safety(results[line])
                except ValueError as exc:
                    if line == "M" or "false resignation stop" not in str(exc):
                        raise
                    row["stopped"] = "false resignation stop"
                    self.stopped[line] = g
                    marker = self.run / "lines_stopped" / f"{line}.json"
                    if os.path.lexists(marker):  # written by an earlier attempt: reuse only if it matches
                        check(read(regular(marker)) == {"generation": g}, f"stopped-line record for {line}")
                    elif self.live:
                        (self.run / "lines_stopped").mkdir(exist_ok=True)
                        write(marker, {"generation": g})
                return row
            if spec["kind"] == "calibration":
                report = self.calibration()
                return {"lines": self.active_lines(), "report": report,
                        "report_sha256": vlc_calibration.digest(report)}
            row = {k: v for k, v in spec.items() if k != "kind"}
            vlc_matches.check(self.run, self.bank, self.si, row)
            return dict(row, seal=sha(self.dest(spec) / "DONE"))
        except ValueError as exc:
            if self.live:
                raise Stopped(f"{spec['label']}: {exc}") from exc
            raise

    def skipped(self, spec: dict) -> bool:
        return spec["kind"] in ("generation", "cell") and spec["line"] in self.stopped

    def finish(self) -> dict:
        results: dict[str, list[dict]] = {line: [] for line in LINES}
        identity: dict = {}
        calibration: dict = {}
        cells = []
        prepared: dict = {}
        for index, spec in enumerate(self.plan):
            if self.skipped(spec):
                continue
            if spec["kind"] == "generation" and not prepared:
                prepared = self.prepared()
            ns = self.job(index)
            out = self.post(spec, results)
            out["ns"] = ns
            if spec["kind"] == "identity":
                identity = out
            elif spec["kind"] == "cell":
                cells.append(out)
            elif spec["kind"] == "calibration":
                calibration = out
            if self.live:
                print(f"validated {spec['label']}" + ("" if ns is None else f" after {ns / NS:.2f}s"), flush=True)
        for line in LINES:
            last = self.stopped.get(line, BASE + N)
            expected = {f"gen_{g:04d}" for g in range(last + 1)}
            check({p.name for p in (self.run / line / "loop").glob("gen_*")} == expected, "generation roster")
        check({p.name for p in (self.run / "cells").iterdir()} == {c["label"] for c in cells}, "cell roster")
        check(len(cells) == len(vlc_matches.plan(frozenset(self.stopped))), "cell count")
        check({p.name for p in (self.run / "identity").iterdir()} == {IDENTITY_LABEL}, "identity roster")
        check({p.name for p in self.jobs.iterdir()} == {r["name"] + ext for r in self.trace for ext in (".json", ".log")},
              "job roster")
        check(not os.path.lexists(self.run / "active.json"), "open request")
        check(stopped_lines(self.run) == self.stopped, "stopped-line records")
        return {
            "start": self.start_hash,
            "prepared": sha(self.run / "prepared.json"),
            "attempts": [sha(self.run / "attempts" / f"{k:02d}.json") for k in range(len(self.attempts))],
            "jobs": self.trace,
            "identity": identity,
            "generations": results,
            "stopped": self.stopped,
            "cells": cells,
            "calibration": calibration,
        }


def job_ns(rec: dict) -> int | None:
    if rec.get("recovered") is not None:
        r = rec["recovered"]
        return None if r["begin_wall"] is None else r["end_wall"] - r["begin_wall"]
    return rec["end"] - rec["begin"]


def glob_escape(text: str) -> str:
    return re.sub(r"([*?\[])", r"[\1]", text)


# ── Claim, resume and recount ──────────────────────────────────────────────


def first_unsealed(run: Path) -> dict | None:
    """The first planned job without a sealed record (records only; the walk validates)."""
    stopped = stopped_lines(run)
    for spec in plan():
        if spec["kind"] in ("generation", "cell") and spec["line"] in stopped:
            continue
        ok = False
        for p in (run / "jobs").glob(f"{glob_escape(spec['label'])}_a*_*.json"):
            m = RECORD.match(p.name)
            if m and m["label"] == spec["label"] and sealed(read(regular(p))):
                ok = True
        if not ok:
            return spec
    return None


def move_aside(run: Path, k: int) -> list[str]:
    """Move every trace of unfinished work under aside/<k>. Nothing is deleted.

    A first unsealed job whose child finished (its completion file exists) is not unfinished: its output and
    its unrecorded launch log stay in place for Run.recover to seal from that evidence, or to stop on."""
    folder = run / "aside" / f"{k:02d}"
    moved: list[str] = []

    def move(p: Path) -> None:
        if os.path.lexists(p):
            rel = p.relative_to(run)
            target = folder / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            os.rename(p, target)
            moved.append(str(rel))

    spec = first_unsealed(run)
    finished = spec is not None and finished_output(run, spec)
    move(run / "active.json")
    for log in sorted((run / "jobs").glob("*.log")):
        m = RECORD.match(log.name)
        keep = finished and spec is not None and m is not None and m["label"] == spec["label"]
        if not log.with_suffix(".json").exists() and not keep:
            move(log)
    if not (run / "prepared.json").exists():
        for name in ("prepared.pending", *LINES):
            move(run / name)
    if spec is not None and not finished:
        move(job_dest(run, spec))
        if spec["kind"] == "generation":
            loop, g = run / spec["line"] / "loop", spec["generation"]
            move(loop / "dup_sketch" / f"through_gen_{g:04d}.npz")
            move(loop / "openings_seen" / f"through_gen_{g:04d}.npy")
    return moved


def survivors(run: Path) -> list[int]:
    """Processes other than this one that name the run directory: a child an earlier supervisor left."""
    needle = str(run).encode()
    found = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        try:
            if needle in (p / "cmdline").read_bytes():
                found.append(int(p.name))
        except OSError:
            continue
    return found


def new_attempt(k: int, argv: list[str], start_hash: str, aside: list[str]) -> dict:
    return {"k": k, "pid": os.getpid(), "wall": time.time_ns(), "mono": time.monotonic_ns(), "boot": boot_id(),
            "argv": argv, "start": start_hash, "aside": aside}


def execute(si: dict) -> int:
    run = Path(si["run"])
    try:
        data = Run(si, True).finish()
    except Interrupted as exc:
        print(f"paused: {exc}; resume with the registered resume command", flush=True)
        return EXIT_PAUSED
    except Stopped as exc:
        write(run / "stopped.json", {"reason": str(exc), "attempt": current_attempt(run)["k"], "wall": time.time_ns()})
        print(f"stopped: {exc}", flush=True)
        return EXIT_STOPPED
    check(not _signals, "supervisor interrupted")
    write(run / "end.json", dict(**data, wall=time.time_ns(), mono=time.monotonic_ns()))
    print("end seal", sha(run / "end.json"), flush=True)
    return 0


def claim(a: dict, argv: list[str]) -> int:
    run = Path(a["run"])
    si = start(a, os.getpid(), time.time_ns(), time.monotonic_ns(), boot_id())
    need = projected_bytes(plan(), False) + RUN_FLOOR
    check(shutil.disk_usage(run.parent).free >= need, f"claim needs {need / GIB:.1f} GiB free")
    with Path(a["permit"]).with_suffix(".used").open("x"):
        pass
    run.mkdir(mode=0o700)
    lock = (run / "supervisor.lock").open("x")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    write(run / "start.json", si)
    for name in ("jobs", "cells", "identity", "attempts", "aside"):
        (run / name).mkdir()
    att = {"k": 0, "pid": si["pid"], "wall": si["wall"], "mono": si["mono"], "boot": si["boot"], "argv": argv,
           "start": sha(run / "start.json"), "aside": []}
    write(run / "attempts/00.json", att)
    return execute(si)


def resume(a: dict, start_sha: str, argv: list[str]) -> int:
    run = Path(a["run"])
    check(sha(run / "start.json") == start_sha, "external start seal")
    si = read(run / "start.json")
    check(si == start(a, si["pid"], si["wall"], si["mono"], si["boot"]), "start record")
    check(Path(a["permit"]).with_suffix(".used").exists(), "unclaimed permit")
    for name in ("end.json", "stopped.json"):
        check(not os.path.lexists(run / name), f"finished run ({name})")
    lock = (run / "supervisor.lock").open("r")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise ValueError("another supervisor holds the run") from exc
    check(not survivors(run), "a process from an earlier attempt still names the run")
    k = len(attempts(run))
    check(time.time_ns() + RESERVE_S["generation"] * NS < si["deadline"], "budget exhausted")
    aside = move_aside(run, k)
    write(run / "attempts" / f"{k:02d}.json", new_attempt(k, argv, start_sha, aside))
    return execute(si)


def recount(a: dict, seal: str) -> dict:
    run = Path(a["run"])
    check(sha(run / "end.json") == seal, "external end seal")
    end = read(run / "end.json")
    si = read(run / "start.json")
    check(si == start(a, si["pid"], si["wall"], si["mono"], si["boot"]), "start record")
    check(not os.path.lexists(run / "stopped.json"), "stopped run")
    schedule = Run(si, False)
    data = schedule.finish()
    check(tc.digest(dict(**data, wall=end["wall"], mono=end["mono"])) == tc.digest(end), "inconsistent execution")
    check(end["wall"] <= si["deadline"], "budget")
    result = vlc_matches.decide(run, Path(si["bank"]), si, frozenset(end["stopped"]))
    check(sha(run / "end.json") == seal, "seal changed")
    jobs = end["jobs"]
    return dict(
        **result,
        weighting=si["weighting"],
        identity=end["identity"],
        seal=seal,
        attempts=len(end["attempts"]),
        job_ns=sum(r["ns"] for r in jobs if r["code"] == 0),
        stopped_lines=end["stopped"],
        refusal_ns=sum(r["ns"] for r in jobs if r["code"] == 8),
        refusals=len([r for r in jobs if r["code"] == 8]),
        refusal_wait_ns=sum(r["wait_ns"] for r in jobs),
        interrupted_ns=sum(r["ns"] for r in jobs
                           if r["interrupted"] and r["interrupted"] != "failed" and r["recovered"] is None),
        failed_ns=sum(r["ns"] for r in jobs if r["interrupted"] == "failed"),
        replays=len([r for r in jobs if r["interrupted"] == "failed"]),
        replayed_jobs=[r["name"] for r in jobs if r["interrupted"] == "failed"],
        recovered_jobs={r["name"]: r["recovered"] for r in jobs if r["recovered"] is not None},
        recovered_ns=sum(r["ns"] or 0 for r in jobs if r["recovered"] is not None),
        calibration=end["calibration"],
        wall_ns=end["wall"] - si["wall"],
    )


def main() -> int:
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("action", choices=("run", "resume", "verify"))
    p.add_argument("--permit", required=True, type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--start-sha256")
    p.add_argument("--end-sha256")
    args = p.parse_args()
    a = authorization(args.permit, args.sha256)
    if args.action == "verify":
        check(bool(args.end_sha256), "missing end seal")
        print(json.dumps(recount(a, args.end_sha256), sort_keys=True, allow_nan=False))
        return 0
    argv = canonical(args.action, str(args.permit), args.sha256, args.start_sha256)
    check(sys.orig_argv[1:] == argv and args.end_sha256 is None, "noncanonical invocation")
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupted)
    if args.action == "run":
        check(args.start_sha256 is None, "noncanonical invocation")
        return claim(a, argv)
    check(bool(args.start_sha256), "missing start seal")
    return resume(a, args.start_sha256, argv)


if __name__ == "__main__":
    sys.exit(main())
