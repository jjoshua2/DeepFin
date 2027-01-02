"""CPU supervisor and deterministic recount for VN: the lines of scripts/vn_checks.py forked from a sealed VK run.

VK's supervisor (scripts/vk_control.py) with a roster read from the parent's panel decision: M always, W when a
VK arm gained, T and H from that line, P when both auxiliary targets gained. The parent (a sealed VK-kind run and
its decision file) is named in the permit; vn_checks binds it. Schedule, fixed at the claim by the table alone:
the identity collect I, then rounds of one generation per line, with H's fewer generations placed by
vn_checks.schedule (a line other than M that hit its false-resignation stop skips its later generations). No match
is played under this supervisor. Commands (absolute paths, CPython 3.13 with CPU-only PyTorch):

    run     --permit P --sha256 S                       single use: claims the run and starts it
    resume  --permit P --sha256 S --start-sha256 T      after a host stop or a deliberate pause
    verify  --permit P --sha256 S --end-sha256 E        offline; prints continue_from and elapsed time per line

Exit 0 is the end seal. Exit 75 is a resumable stop: marker, signal, disk or memory floor, clock jump, GPU
gate refusals for 30 minutes, or a child that failed after admission and left no complete output (the second
failure of one job and the fourth in the run are terminal). The disk floor is checked against the next job
only, so a run whose free space was taken by something else pauses instead of dying. Exit 13 is a terminal
stop (stopped.json) of the whole run: budget, a failure cap, a complete output left by a failed child, a
generation the child's own check rejected (exit 12 and invalid.json) or that fails the supervisor's checks (the
line's lever not shown acting is one of them), M's false-resignation stop, the identity check. A resume seals a
job whose child finished (completion file present) before its record was written, if its full checks pass, and
otherwise moves the unfinished job aside and replays it. Nothing is deleted. Every validated generation prints
one ``health`` JSON line with its line name.

Overlapped validation (``OVERLAP_VALIDATION``, run level, off; the start record carries ``overlap_validation`` only
when on). Off, each generation is validated before the next job is launched. On, "validated before launch" becomes
"validated before it is consumed, and before anything is sealed on it": a generation's validation (the same
``check_generation`` on the same sealed files) runs on a thread of this CPU process while the next job starts, and a
generation child uses no parent net or row and writes nothing until the job dispatched before it has passed (before
that it only checks its parent's sealed files). The pass is a durable marker, ``validated/<label>_aKK.json``,
written by this process only on a pass; the child names it in its log and the walk checks it there. A failed
validation stops the run as before (exit 13, ``stopped.json``, the same reason), after stopping the job it overlapped,
which has written nothing; a crash propagates as before; a validation that does not end within
``VALIDATION_TIMEOUT_S`` is a resumable stop. Whatever else ends the run while a validation runs (a signal, a marker, a
refused dispatch, a child that ended by itself) waits for that validation, which decides first, as it does off. The
identity collect stays serial. A child's wait for the marker is inside its own job's time: when a validation outlasts
the next job's start, the rest of it is charged to the line of that next job in the elapsed times per line (off, a
validation runs between two jobs and is charged to no line).
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_anti_engine.utils.child_group import child_running, stop_child_group
from scripts import run_block, vm_checks, vn_checks
from scripts import tied_control as tc
from scripts import tied_phase_checks as tpc
from scripts.tied_prepare import COLLECT, check, read, regular, sha
from scripts.vn_checks import CONTROL as CONTROL_LINE, LINES, RUN_PREFIX, job_label, sync, write
from scripts.vlc_checks import EXIT_INVALID, INVALID
from scripts.vm_control import (
    CHILD_FLOOR,
    EXIT_PAUSED,
    EXIT_STOPPED,
    GIB,
    IDENTITY_LABEL,
    MAX_JOB_FAILURES,
    MAX_RUN_FAILURES,
    MEMORY_KIB,
    NS,
    RECORD,
    REFUSAL_FAST,
    REFUSAL_WAIT_S,
    RESUMABLE,
    RUN_FLOOR,
    SHARED_PAUSE,
    VSC_END,
    VSC_NAME,
    Interrupted,
    Stopped,
    attempts,
    boot_id,
    boundary,
    completion_file,
    current_attempt,
    finished_before_stop,
    finished_files,
    glob_escape,
    halt,
    identity_compare,
    job_dest,
    job_ns,
    mem_available_kib,
    new_attempt,
    sealed,
    survivors,
)

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "scripts/vn_control.py"
PHASE = ROOT / "scripts/rl_vn_phase.py"
TOOL, TAG = "rl_vn_phase", "VN"
ROSTER = {"run", "bank", "revision", "native", "gpu_python", "vsc", "parent"}
recount_decision = vn_checks.recount_decision  # replaced in tests: the recount plays no part in the schedule

# Wall-time budget from the claim: at most 96 generation jobs at about 7 min and H's at about twice that (about
# 14 h in all) plus the identity collect and the copies, with about 80 h of margin for pauses, as VK's.
# Expiry is terminal.
BUDGET_S = 96 * 3600
RESERVE_S = {"identity": 900, "generation": 1800}  # a 32/200 generation takes about twice a 16/100 one

# Disk, from VTP-20261216's real sizes (as VM): a generation 591 MiB on disk, VSC's identity collect 232 MiB.
# Each line holds its own copy of the parent's retained lineage; its size is measured from the parent at the
# claim (vn_checks.lineage_bytes) and recorded in start.json. Keep everything: nothing is pruned while live.
JOB_BYTES = {"identity": 300 * 2**20, "generation": 640 * 2**20}
COPY_SLACK = GIB  # directories and block rounding of the four copies

# Overlapped validation (module text). Set True in a commit before a claim; the start record seals it, so a resume or
# a recount at the other setting refuses the start record.
OVERLAP_VALIDATION: bool = False
# A validation takes about 4 s live (VO's median 3.7 s between jobs), 5 s replayed on a loaded host: this is a hang.
VALIDATION_TIMEOUT_S = 600
VALIDATED = "validated"  # the markers' folder in the run
MARKER = re.compile(r"^(?P<label>[A-Z]-\d+)_a(?P<k>\d{2})\.json$")
MARKER_FIELDS = {"label", "attempt", "seal", "row", "begin", "end"}


def legible(path: Path) -> bool:
    """Whether a request that a resume moved aside parses. One that does not (empty, zero-filled, cut short) says
    nothing and counts as missing; one that parses is compared, whatever it holds; a read error raises."""
    raw = regular(path).read_bytes()
    try:
        json.loads(raw)
    except ValueError:
        return False
    return True


# ── Registration ───────────────────────────────────────────────────────────


def plan(base: int, lines: dict[str, dict]) -> list[dict]:
    """Every job in order, for no stopped line: the identity collect, then vn_checks.schedule's generations.
    The walk skips a stopped line's later generations."""
    jobs: list[dict] = [{"label": "I", "kind": "identity"}]
    jobs.extend({"label": job_label(line, g), "kind": "generation", "line": line, "generation": g}
                for line, g in vn_checks.schedule(base, lines))
    return jobs


def plan_of(si: dict) -> list[dict]:
    return plan(si["base"], {line: {"n": si["n"][line], "source": si["source"][line]} for line in si["lines"]})


def prepare_bytes(lineage: dict[str, int]) -> int:
    """One private copy of its source line's retained lineage per line."""
    return sum(lineage.values()) + COPY_SLACK


def projected_bytes(jobs: list[dict], prepared: bool, lineage: dict[str, int]) -> int:
    return sum(JOB_BYTES[j["kind"]] for j in jobs) + (0 if prepared else prepare_bytes(lineage))


def dispatch_need(spec: dict, prepared: bool, lineage: dict[str, int]) -> int:
    """The next job's projected write (the copies too, before the first generation). With RUN_FLOOR on top this
    is what one dispatch needs free; the rest of the run's projection is checked only at the claim."""
    return projected_bytes([spec], spec["kind"] == "identity" or prepared, lineage)


def claim_bytes(jobs: list[dict], lineage: dict[str, int]) -> int:
    """Free space the claim requires: the lineage copies, the identity collect, every generation job, the floor."""
    return projected_bytes(jobs, False, lineage) + RUN_FLOOR


def stopped_lines(run: Path, lines: tuple[str, ...] = LINES, control: str = CONTROL_LINE, left: list[Path] | None = None) -> dict[str, int]:
    """Lines other than the control ended by their own stop, as the live supervisor recorded them. ``left``: files that a
    resume is about to move aside (``Run.unfinished``)."""
    folder = run / "lines_stopped"
    out: dict[str, int] = {}
    if folder.is_dir():
        for p in (x for x in sorted(folder.iterdir()) if x not in (left or [])):
            check(p.suffix == ".json" and p.stem in lines and p.stem != control, "stopped-line roster")
            out[p.stem] = int(read(regular(p))["generation"])
    return out


def finished_output(run: Path, spec: dict) -> bool:
    """The child got as far as its completion file, or its own validity rejection."""
    d = job_dest(run, spec)
    return os.path.lexists(d / completion_file(spec)) or (spec["kind"] == "generation" and os.path.lexists(d / INVALID))


def admitted(log: str, tool: str = TOOL, tag: str = TAG, passes: tuple[str, ...] = ("OK",)) -> bool:
    """The child passed its own fresh gate and said so once."""
    try:
        tc.admission(log, True, 0, tool, tag, passes)
    except ValueError:
        return False
    return True


def canonical(action: str, permit: str, pin: str, start_sha: str | None = None, control: Path = CONTROL) -> list[str]:
    tail: list[str] = [] if start_sha is None else ["--start-sha256", start_sha]
    return ["-IB", str(control), action, "--permit", permit, "--sha256", pin, *tail]


def private_run(run: Path, bank: Path, parent_run: Path, prefix: str = RUN_PREFIX) -> bool:
    return (run.parent.resolve(strict=True) == run.parent
            and not run.is_relative_to(bank)
            and not run.is_relative_to(ROOT)
            and not run.is_relative_to(parent_run)
            and not parent_run.is_relative_to(run)
            and re.fullmatch(prefix + r"-\d{8}", run.name) is not None)


def vsc_evidence(vsc: Path, run: Path) -> None:
    """The sealed run the pre-entry identity collect is compared with."""
    check(
        vsc.resolve(strict=True) == vsc
        and vsc.name == VSC_NAME
        and not vsc.is_relative_to(run)
        and sha(vsc / "end.json") == VSC_END,
        "VSC evidence",
    )


def authorization(permit: Path, pin: str) -> dict:
    check(permit.is_absolute() and sha(permit) == pin, "external permit digest")
    a = read(permit)
    check(set(a) == ROSTER, "permit fields")
    tc.source(a)
    bank, run, vsc = Path(a["bank"]), Path(a["run"]), Path(a["vsc"])
    parent = vn_checks.parent_boundary(a["parent"], bank, recount_decision)
    lines = vn_checks.roster(parent["winner"], parent["pair"])
    check(bank.resolve(strict=True) == bank and private_run(run, bank, Path(parent["run"])), "private run path")
    vsc_evidence(vsc, run)
    vn_checks.settings_round_trip(parent)
    return {
        **a,
        "permit": str(permit),
        "pin": pin,
        "parent": parent,
        "base": parent["base"],
        "lines": list(lines),
        "n": {k: v["n"] for k, v in lines.items()},
        "source": {k: v["source"] for k, v in lines.items()},
        "levers": {k: vn_checks.levers(k, v["source"]) for k, v in lines.items()},
        "common": vn_checks.vk_checks.COMMON,
        "t_weight": vn_checks.T_WEIGHT,
        "horizons": vn_checks.HORIZONS,
        "deep": vn_checks.DEEP,
        "lr": dict.fromkeys(lines, vm_checks.LR),
        "mult": vm_checks.MULT,
        "w_wdl": {k: parent["lines"][k]["w_wdl"] for k in lines},
        "weighting": vm_checks.WEIGHTING,
        "budget_s": BUDGET_S,
        "stop_all": str(bank / "STOP_ALL"),
        "pause": str(bank / SHARED_PAUSE),
        "train_jsonl": parent["train_jsonl"],
        "train_sha256": parent["train_sha256"],
        "syzygy": parent["syzygy"],
        "lineage_bytes": vn_checks.lineage_bytes(parent),
    }


def start(a: dict, pid: int, wall: int, mono: int, boot: str) -> dict:
    """The start record. A run continued from its stopped first part (scripts/vp_continue.py) keeps that part's deadline."""
    deadline = a["predecessor"]["deadline"] if "predecessor" in a else wall + BUDGET_S * NS
    return dict(**a, pid=pid, wall=wall, mono=mono, boot=boot, deadline=deadline,
                **({"overlap_validation": True} if OVERLAP_VALIDATION else {}))


# ── Overlapped validation ──────────────────────────────────────────────────


def marker_path(run: Path, label: str, k: int) -> Path:
    """The record that generation ``label`` passed the supervisor's validation in attempt ``k``."""
    return run / VALIDATED / f"{label}_a{k:02d}.json"


def publish(path: Path, data: dict) -> None:
    """``write`` under a temporary name, then give the record its own: a reader (the waiting child) sees all of a
    record that is on the disk, or nothing. A resume moves a temporary one aside."""
    check(not os.path.lexists(path), f"record exists: {path.name}")
    pending = path.with_name(path.name + ".pending")
    write(pending, data)
    os.rename(pending, path)
    sync(path.parent)


class Validation:
    """One generation's validation (``Run.audit``: ``check_generation`` on its sealed files) on a thread of this
    process, whose PyTorch is a CPU build: it can hold no GPU. The thread only reads; what the outcome decides (the
    row, the stop rules, the marker) is done by the supervisor's own thread in ``Run.watch``. A daemon: a run stopped
    by its timeout, or by the loss of the supervisor's thread, does not wait for it."""

    def __init__(self, spec: dict, ns: int | None, results: dict[str, list[dict]],
                 audit: Callable[[dict], dict]) -> None:
        self.spec, self.ns, self.results = spec, ns, results
        self.row: dict | None = None
        self.error: BaseException | None = None  # what the thread raised
        self.failure: BaseException | None = None  # the stop it calls for, raised by Run.settle
        self.begin = time.monotonic_ns()
        self.end: int | None = None
        self.said = False  # that a stop waits for it (Run.outcome)
        self.deadline = self.begin + VALIDATION_TIMEOUT_S * NS
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(audit,), name=f"validate {spec['label']}", daemon=True)
        self.thread.start()

    def _run(self, audit: Callable[[dict], dict]) -> None:
        try:
            self.row = audit(self.spec)
        except BaseException as exc:  # every outcome reaches the supervisor's thread, which stops the run on it
            self.error = exc
        finally:
            self.end = time.monotonic_ns()
            self.done.set()


# ── Stop conditions ────────────────────────────────────────────────────────

_signals: list[int] = []


def interrupted(signum: int, _frame: object) -> None:
    _signals.append(signum)


def markers(si: dict) -> list[Path]:
    run, bank = Path(si["run"]), Path(si["bank"])
    loops = [run, *(run / line / "loop" for line in si["lines"]), (bank / SHARED_PAUSE).parent]
    return [Path(si["stop_all"]), Path(si["pause"]), *(p / m for p in loops for m in ("STOP", "PAUSE"))]


def stop_reason(si: dict, att: dict, reserve: int = 0, dispatch_bytes: int | None = None) -> str | None:
    """None, or why the run must stop now. ``dispatch_bytes`` is the next job's projected write: a dispatch
    needs it plus RUN_FLOOR free, a running child CHILD_FLOOR (a start record's ``disk_floor``, VP's, replaces both).
    Either shortfall is a resumable pause."""
    if _signals:
        return "signal"
    reason = boundary(si, att, time.time_ns(), time.monotonic_ns(), reserve)
    if reason:
        return reason
    if any(os.path.lexists(p) for p in markers(si)):
        return "marker"
    free = shutil.disk_usage(si["run"]).free
    if dispatch_bytes is None:
        return "disk" if free <= si.get("disk_floor", CHILD_FLOOR) else None
    if free < dispatch_bytes + si.get("disk_floor", RUN_FLOOR):
        return "disk"
    return "memory" if mem_available_kib() < MEMORY_KIB else None


# ── Attempts ───────────────────────────────────────────────────────────────


def check_attempts(si: dict, found: list[dict], start_hash: str, control: Path = CONTROL) -> None:
    run = Path(si["run"])
    check(bool(found), "no attempt")
    for k, att in enumerate(found):
        expected = canonical("run" if k == 0 else "resume", si["permit"], si["pin"], None if k == 0 else start_hash, control)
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


def require_supervisor(run: Path, pid: int) -> tuple[dict, dict]:
    """The start record and the current attempt, whose supervisor process ``pid`` is, under the run's permit."""
    si = read(run / "start.json")
    att = current_attempt(run)
    check(att["pid"] == pid > 1 and run == Path(si["run"]), "wrong supervisor")
    args = Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    check(args[1:] == att["argv"] and sha(Path(si["permit"])) == si["pin"], "unapproved supervisor")
    return si, att


def require_parent(run: Path, label: str) -> None:
    """Called by every GPU child: started by this attempt's supervisor for this exact request. In a run with blocks a generation is
    started by the conductor of one, whose parent is that supervisor (scripts/run_block.py)."""
    start, parent = read(run / "start.json"), os.getppid()
    if "block" in start and label != "I":
        parent = run_block.starter(start, sha(run / "start.json"), parent)
    si, att = require_supervisor(run, parent)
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


class Run:
    """Record and replay the fixed schedule. Only live mode starts children or writes.

    What is VN's own is the five names below and ``planned``: a later run with its own supervisor command, child,
    checks and table (scripts/vo_control.py) replaces those and keeps the rest."""

    CONTROL, PHASE, TOOL, TAG = CONTROL, PHASE, TOOL, TAG
    CHECKS: Any = vn_checks  # LINES, prepare, verify_prepared, check_generation
    GATE_PASSES: tuple[str, ...] = ("OK",)  # the GPU gate's words a child may start on
    GATE_WAIT_S: int | None = REFUSAL_WAIT_S  # how long a job waits for the GPU before the run pauses; None: until the budget ends

    @staticmethod
    def planned(si: dict) -> list[dict]:
        return plan_of(si)

    def __init__(self, si: dict, live: bool) -> None:
        self.si = si
        self.run, self.bank = Path(si["run"]), Path(si["bank"])
        self.live = live
        self.start_hash = sha(self.run / "start.json")
        self.jobs = self.run / "jobs"
        self.attempts = attempts(self.run)
        check_attempts(si, self.attempts, self.start_hash, self.CONTROL)
        self.att = self.attempts[-1]
        self.clock: dict[int, int] = {}
        self.closed = -1
        self.trace: list[dict] = []
        self.failures: list[str] = []  # labels of accepted failed-after-admission records, in order
        self.stopped: dict[str, int] = {}  # a line other than M -> the generation whose false-resignation stop ended it
        self.plan = self.planned(si)
        # Overlapped validation (module text): as the start record says, whatever this revision's switch is.
        self.overlap = si.get("overlap_validation") is True
        self.resumable = (*RESUMABLE, "validation") if self.overlap else RESUMABLE
        self.pending: Validation | None = None  # live: the last generation's validation, while the next job starts
        self.previous: str | None = None  # the generation job dispatched before the next one; None after the identity
        self.validated: dict[str, dict] = {}  # label -> seal and row digest of each generation this walk validated
        if self.live and self.overlap:
            print("overlapped validation: each generation is validated while the next job starts", flush=True)

    def admission(self, log_text: str, code: int) -> None:
        """What a job's log says of the GPU gate is what its exit code wants. A later run may start its jobs otherwise."""
        tc.admission(log_text, True, code, self.TOOL, self.TAG, self.GATE_PASSES)

    def admitted(self, log_text: str) -> bool:
        return admitted(log_text, self.TOOL, self.TAG, self.GATE_PASSES)

    # requests
    def active_lines(self) -> list[str]:
        return [x for x in self.si["lines"] if x not in self.stopped]

    def argv(self, spec: dict) -> list[str]:
        py, run = self.si["gpu_python"], str(self.run)
        if spec["kind"] == "identity":
            return [py, "-IBu", str(self.PHASE), "identity", "--run", run, "--start-sha", self.start_hash]
        if spec["kind"] == "generation":
            # Only a run whose start record holds the switch: every earlier run's requests keep their recorded argv.
            skip = ["--skip-resume-files"] if tpc.skips_resume_files(self.si) else []
            return [py, "-IBu", str(self.PHASE), "generation", "--run", run, "--start-sha", self.start_hash,
                    "--line", spec["line"], "--generation", str(spec["generation"]), *skip]
        raise ValueError(f"job kind {spec['kind']}")

    def dest(self, spec: dict) -> Path:
        return job_dest(self.run, spec)

    # A generation the child's own check rejected (exit 12) is terminal for the run. A later run may let it end its line
    # only (scripts/vp_control.py): it replaces both.
    def ends_line(self, spec: dict) -> bool:
        del spec
        return False

    def reject(self, spec: dict, rec: dict, log_text: str) -> None:
        del spec, rec, log_text
        raise ValueError("terminal record")

    @staticmethod
    def unfinished(run: Path) -> list[Path]:
        """What the last attempt had not finished writing (``publish``): a resume moves it aside, and it is never read. Also a
        line's stop that does not parse: the walk comes to the same stop and writes it again."""
        held, ended = (sorted(d.iterdir()) if d.is_dir() else [] for d in (run / VALIDATED, run / "lines_stopped"))
        return [*(q for q in held if MARKER.match(q.name) is None), *(q for q in ended if q.suffix != ".json" or not legible(q))]

    def request(self, spec: dict, k: int) -> dict:
        prepared = None if spec["kind"] == "identity" else sha(self.run / "prepared.json")
        out = {"label": spec["label"], "argv": self.argv(spec), "start": self.start_hash, "attempt": k,
               "prepared": prepared}
        if self.overlap and spec["kind"] == "generation":
            out["after"] = self.previous  # the child waits for this job's marker before its work
        return out

    def records(self, label: str) -> list[tuple[Path, dict]]:
        found = []
        for p in self.jobs.glob(f"{glob_escape(label)}_a*_*.json"):
            m = RECORD.match(p.name)
            if m and m["label"] == label:
                found.append(((int(m["k"]), int(m["i"])), p))
        found.sort()
        return [(p, read(regular(p))) for _, p in found]

    # execution
    def launch(self, request: dict, log: Path, reserve: int, need: int, popen: Callable[..., Any] | None = None) -> dict:
        """``popen``: starts the job in place of ``subprocess.Popen``, with the same arguments (scripts/run_block.py)."""
        active = self.run / "active.json"
        reason = stop_reason(self.si, self.att, reserve, need)
        if reason:
            halt(reason)
        write(active, request)
        # By default numpy asks for 2 MiB pages for every large array. On a machine full of page cache the page faults then stall in
        # memory compaction, mostly for nothing (four players writing their rows at once: 9.2 to 13.6 s against 3.3; the learn
        # step's copy of a generation: 5 to 7 s against 3.5, measured with another switch). Where that holds and where not stands under
        # "Large pages" in docs/simple_rl_loop.md. The job's collect processes inherit the setting.
        env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMPY_MADVISE_HUGEPAGE="0")
        stop = None
        with log.open("xb") as f:
            wall, begin = time.time_ns(), time.monotonic_ns()
            child = (popen or subprocess.Popen)(request["argv"], start_new_session=True, env=env,
                                                cwd=self.run, stdin=subprocess.DEVNULL,
                                                stdout=f, stderr=subprocess.STDOUT)
            try:
                while child_running(child):
                    stop = stop_reason(self.si, self.att, 20)
                    if stop:
                        break
                    self.meanwhile(request["label"])
                    if self.pending is not None and self.watch() is not None:
                        stop = "validation"  # the job before failed: this child is still waiting and has written nothing
                        break
                    time.sleep(0.25)
            finally:
                self.puts_away(child)
            end, done = time.monotonic_ns(), time.time_ns()
            code = child.returncode
            os.fsync(f.fileno())  # the record holds its digest: a crash must not cut the log behind a synced record
        if code in (0, 8):
            # The child's own exit decides: a success stands, and a refusal stays a refusal even when a stop
            # arrived in the same poll; the next dispatch sees that stop and halts before any launch.
            stop = None
        elif stop is None:
            stop = stop_reason(self.si, self.att)  # a signal or marker that arrived with the child's exit
            if stop is None and self.outcome(f"{request['label']} ended by itself, exit {code}") is not None:
                stop = "validation"  # the job before failed: this child ended by itself, with no marker and no work
        check(read(active) == request, "active request changed")
        active.unlink()
        return {"request": request, "wall": wall, "begin": begin, "end": end, "done": done, "code": code,
                "log": sha(log), "interrupted": stop, "attempt": request["attempt"]}

    def meanwhile(self, label: str) -> None:
        """Called four times a second while ``label`` runs. A later run looks after its players here."""
        del label

    def puts_away(self, child: Any) -> None:
        """A job has ended, or must: nothing of it is left after this. A later run may know that already."""
        stop_child_group(child)

    def classify(self, spec: dict, rec: dict, log_text: str) -> None:
        """Mark a just-finished launch before its record is written. Validity rejections are terminal."""
        dest = self.dest(spec)
        if rec["code"] in (0, 8):
            return
        if rec["interrupted"] is not None:
            if os.path.lexists(dest / completion_file(spec)):
                rec["complete"] = True  # killed after finishing: never replayed, never sealed from a kill
            return
        if not self.admitted(log_text):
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
        found = self.records(label)
        if found:
            self.settle()  # overlapped: the job before is validated before this job's records are judged
        for path, rec in found:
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
            self.settle()  # nothing is sealed on a generation before its validation has passed
            path, rec = self.recover(spec)
            try:
                check(self.accept(spec, path, rec, reserve, refusals), "recovered record")
            except ValueError as exc:
                raise Stopped(f"{label}: completed output cannot be sealed: {exc}") from exc
            return job_ns(rec)
        need = dispatch_need(spec, (self.run / "prepared.json").exists(), self.si["lineage_bytes"])
        first: int | None = None
        while True:
            self.hold(label, reserve)
            check(not self.occupied(dest), "occupied output")
            tc.source(self.si)
            check(sha(self.run / "start.json") == self.start_hash, "changed claim")
            name = f"{label}_a{k:02d}_{refusals.get(k, 0)}"
            path, log = self.jobs / (name + ".json"), self.jobs / (name + ".log")
            rec = self.launch(self.request(spec, k), log, reserve, need)
            self.classify(spec, rec, log.read_text())
            write(path, rec)
            self.settle()  # overlapped: the validation of the job before decides before this job's outcome
            if rec.get("invalid") and not self.ends_line(spec):
                raise Stopped(f"{label}: the child's own check rejected the generation (exit {rec['code']})")
            if rec["interrupted"] == "failed":
                self.failed(spec, rec)
            if rec["interrupted"] and not finished_before_stop(rec) and not rec.get("invalid"):
                halt(rec["interrupted"])
            try:
                if self.accept(spec, path, rec, reserve, refusals):
                    return job_ns(rec)
            except ValueError as exc:
                raise Stopped(f"{label}: {exc}") from exc
            first = rec["begin"] if first is None else first
            n = refusals[k]
            pause = 20 if n <= REFUSAL_FAST else 60
            if self.GATE_WAIT_S is not None and time.monotonic_ns() + pause * NS - first > self.GATE_WAIT_S * NS:
                raise Interrupted(f"{label}: GPU gate refused {n} times over 30 min; resume retries the job")
            self.waits(label, n, time.monotonic_ns() - first, log)
            time.sleep(pause)

    def occupied(self, dest: Path) -> bool:
        """Whether a job that starts now would find output in its place. A later run may know better what lies there."""
        return os.path.lexists(dest)

    def hold(self, label: str, reserve: int) -> None:
        """Called before every launch: a later run may wait here, between two jobs, and go on without a new attempt."""
        del label, reserve

    def carried(self) -> list[dict]:
        """The false resignations of generations before this run that its stop counts too: none, but in a later run's link."""
        return []

    def waits(self, label: str, refusals: int, ns: int, log: Path) -> None:
        """The gate refused ``label`` for the ``refusals``th time, ``ns`` after its first try; ``log``: what it said. A later run speaks here."""
        del label, refusals, ns, log

    @staticmethod
    def counted(si: dict, run: Path) -> dict:
        """The start record with the generations that the sealed run made. A later run can be sealed with fewer than planned."""
        del run
        return si

    def held_request(self, k: int) -> Path | None:
        """The request attempt ``k`` left open, where attempt ``k + 1`` moved it; None when it left none or a damaged
        one (the job's start is then unknown)."""
        held = self.run / "aside" / f"{k + 1:02d}" / "active.json"
        return held if "active.json" in self.attempts[k + 1]["aside"] and legible(held) else None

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
        held = self.held_request(k)
        begin = None
        if held is not None:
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
        if failures.count(label) >= MAX_JOB_FAILURES or len(failures) >= MAX_RUN_FAILURES or self.spent(label):
            raise Stopped(f"{label}: failure cap ({failures.count(label)} for the job, {len(failures)} in the run)")
        raise Interrupted(f"failed child in {label} (exit {rec['code']}); resume replays it from its start")

    def spent(self, label: str) -> bool:
        """Whether this failure of ``label`` is its last for another reason than the two caps. A later run may say so."""
        del label
        return False

    def accept(self, spec: dict, path: Path, rec: dict, reserve: int, refusals: dict[int, int]) -> bool:
        """Validate one record in order. True for the job's success, False for a refusal or interruption."""
        k = rec["attempt"]
        check(0 <= k < len(self.attempts) and k > self.closed, "record outside its attempt")
        check(rec["request"] == self.request(spec, k), "unexpected launch")
        log = path.with_suffix(".log")
        check(rec["log"] == sha(log), "log changed")
        retry = refusals.get(k, 0)
        check(path.name == f"{spec['label']}_a{k:02d}_{retry}.json", "record order")
        check(not rec.get("invalid") or (self.ends_line(spec) and rec.get("recovered") is None), "terminal record")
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
            check(rec["interrupted"] in self.resumable and rec["code"] not in (0, 8)
                  and self.admitted(log.read_text())
                  and os.path.lexists(self.dest(spec) / completion_file(spec)), "finished-before-stop record")
            self.waited(spec, rec, log)
            entry["recovered"] = "child finished before the stop; sealed from its output"
            self.trace.append(entry)
            return True
        if rec["interrupted"] == "failed":
            self.check_failure(spec, rec, log, k)
        if rec["interrupted"] is not None:
            check(rec["interrupted"] in self.resumable and rec["code"] not in (0, 8), "interruption record")
            if rec.get("invalid"):  # it had rejected its generation before the stop reached it: judged as any rejection
                self.reject(spec, rec, log.read_text())
                self.trace.append(entry)
                return True
            self.closed = k
            self.trace.append(entry)
            return False
        check(boundary(self.si, att, rec["wall"], rec["begin"], reserve) is None
              and boundary(self.si, att, rec["done"], rec["end"]) is None, "clock or budget")
        if rec.get("invalid"):
            self.reject(spec, rec, log.read_text())
            self.trace.append(entry)
            return True
        self.admission(log.read_text(), rec["code"])
        if rec["code"] == 0:
            self.waited(spec, rec, log)
        self.trace.append(entry)
        if rec["code"] == 0:
            return True
        refusals[k] = retry + 1
        return False

    def accept_recovered(self, spec: dict, path: Path, rec: dict, log: Path, k: int) -> bool:
        r = rec["recovered"]
        by = r["by_attempt"]
        check(type(by) is int and k < by < len(self.attempts), "recovery attempt")
        check(self.admitted(log.read_text()), "recovered job without a fresh admission")
        check(os.path.lexists(self.dest(spec) / completion_file(spec)), "recovered job without its completion file")
        self.waited(spec, rec, log)
        end, begin = r["end_wall"], r["begin_wall"]
        check(end == rec["done"] == os.stat(log).st_mtime_ns and end < self.attempts[by]["wall"]
              and end <= self.si["deadline"], "recovered end time")
        held = self.held_request(k)
        if held is not None:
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
        check(self.admitted(log.read_text()), "failure without a fresh admission")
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
            need = prepare_bytes(self.si["lineage_bytes"]) + JOB_BYTES["generation"]
            reason = stop_reason(self.si, self.att, RESERVE_S["generation"], need)
            if reason:
                halt(reason)

            def ready() -> None:
                stop = stop_reason(self.si, self.att, RESERVE_S["generation"])
                if stop:
                    halt(stop)

            self.CHECKS.prepare(self.run, ready)
        return self.CHECKS.verify_prepared(self.run)

    def post(self, spec: dict, results: dict[str, list[dict]]) -> dict:
        """Validity after a sealed job. In live mode any failure is terminal for the whole run, except the
        false-resignation stop of a line other than M, which ends that line only (VLC's rule)."""
        try:
            if spec["kind"] == "identity":
                out = identity_compare(self.si)
                check(out["same"], "identity differs from VSC: " + ",".join(out["differences"]))
                return out
            row = self.audit(spec)
            return self.tally(spec, row, results, tc.digest(row) if self.overlap else None)
        except ValueError as exc:
            if self.live:
                raise Stopped(f"{spec['label']}: {exc}") from exc
            raise

    def audit(self, spec: dict) -> dict:
        """The part of ``post`` that reads a sealed generation (``check_generation``, and the actor's round trip in a
        recount). It writes nothing; with overlapped validation it runs on the validation thread."""
        line, g = spec["line"], spec["generation"]
        row = self.CHECKS.check_generation(self.run, line, g)
        if not self.live:
            tc.verify_actor(self.dest(spec), g, None, self.run / line / f"loop/gen_{vn_checks.fork(self.si, line):04d}")
        return row

    def tally(self, spec: dict, row: dict, results: dict[str, list[dict]], digest: str | None = None) -> dict:
        """The rest of ``post`` for a generation, on the supervisor's thread: the row in the results and the
        false-resignation stop. ``digest``: the audit's row, kept for the markers (overlapped validation only)."""
        line, g = spec["line"], spec["generation"]
        row.update(line=line, generation=g, seal=sha(self.dest(spec) / "phase.json"))
        results[line].append(row)
        try:
            counted = [*self.carried(), *resignation_rows(results[line])]
            row["wilson_lower"] = tc.safety(counted) if counted else None
        except ValueError as exc:
            if line == self.CHECKS.CONTROL or "false resignation stop" not in str(exc):
                raise
            row["wilson_lower"] = None
            row["stopped"] = "false resignation stop"
            self.end_line(line, {"generation": g})
        if digest is not None:
            self.validated[spec["label"]] = {"seal": row["seal"], "row": digest}
        return row

    def end_line(self, line: str, record: dict) -> None:
        """``line`` ends at ``record["generation"]``: its later jobs are skipped, by this walk and by every later one."""
        self.stopped[line] = record["generation"]
        marker = self.run / "lines_stopped" / f"{line}.json"
        if os.path.lexists(marker):  # written by an earlier attempt: reuse only if it matches
            check(read(regular(marker)) == record, f"stopped-line record for {line}")
        elif self.live:
            (self.run / "lines_stopped").mkdir(exist_ok=True)
            publish(marker, record)

    def report(self, spec: dict, out: dict) -> None:
        """The ``validated`` line, and a generation's ``health`` line (live)."""
        if self.live:
            ns = out["ns"]
            print(f"validated {spec['label']}" + ("" if ns is None else f" after {ns / NS:.2f}s"), flush=True)
            if spec["kind"] == "generation":
                print("health " + json.dumps(health(out, shutil.disk_usage(self.run).free), sort_keys=True),
                      flush=True)

    # overlapped validation
    def overlaps(self, spec: dict) -> bool:
        """Whether ``spec`` may start while the pending validation runs: when nothing that validation can decide,
        short of stopping the run, changes whether ``spec`` runs. A generation of a line other than the control
        can end its line (the false-resignation stop), which skips that line's next job: that one waits."""
        assert self.pending is not None
        line = self.pending.spec["line"]
        return spec["kind"] == "generation" and (spec["line"] != line or line == self.CHECKS.CONTROL)

    def watch(self) -> BaseException | None:
        """Apply the pending validation's outcome once it is known (supervisor thread only). None while it runs or
        once it has passed (row tallied, marker on the disk); otherwise the stop it calls for, kept until raised:
        a failed check stops the run as ``post`` does, a crash is raised as it was, and a validation past
        ``VALIDATION_TIMEOUT_S`` is a resumable stop."""
        v = self.pending
        if v is None:
            return None
        if v.failure is None:
            label = v.spec["label"]
            if not v.done.is_set():
                if time.monotonic_ns() < v.deadline:
                    return None
                v.failure = Interrupted(f"{label}: its validation did not end within {VALIDATION_TIMEOUT_S} s; "
                                        "the resume validates it again")
            elif v.error is not None:
                v.failure = Stopped(f"{label}: {v.error}") if isinstance(v.error, ValueError) else v.error
            else:
                try:
                    self.conclude(v)
                except Exception as exc:  # kept, and raised by settle once the overlapped job has stopped
                    v.failure = exc
                else:
                    self.pending = None
                    return None
        return v.failure

    def conclude(self, v: Validation) -> None:
        """A validation that ended without error: ``post``'s bookkeeping, then the marker the next child waits for."""
        label, k = v.spec["label"], self.att["k"]
        if v.row is None or v.end is None:
            raise RuntimeError(f"validation of {label} ended without a row")
        try:
            digest = tc.digest(v.row)
            out = self.tally(v.spec, v.row, v.results, digest)
        except ValueError as exc:
            raise Stopped(f"{label}: {exc}") from exc
        publish(marker_path(self.run, label, k),
                {"label": label, "attempt": k, "seal": out["seal"], "row": digest, "begin": v.begin, "end": v.end})
        out["ns"] = v.ns
        self.report(v.spec, out)

    def outcome(self, why: str | None = None) -> BaseException | None:
        """Wait for the pending validation, within its deadline: the stop it calls for, or None once it has passed (or
        when none is pending). A signal does not end the wait, as it does not end a validation that runs off. A stop
        that waits (``why``, or one that has come by itself) says so once per validation."""
        while (v := self.pending) is not None:
            failure = self.watch()
            if failure is not None:
                return failure
            if self.pending is v and not v.said:
                with contextlib.suppress(OSError):  # a line that cannot be written decides nothing
                    if reason := why or stop_reason(self.si, self.att):
                        v.said = True
                        print(f"stopping ({reason}): waiting for the validation of {v.spec['label']}, at most "
                              f"{max(0, v.deadline - time.monotonic_ns()) / NS:.0f} s", flush=True)
            v.done.wait(0.25)
        return None

    def settle(self, why: str | None = None) -> None:
        """Wait for the pending validation and raise the stop it calls for. ``why``: the error that ends the run."""
        failure = self.outcome(why)
        if failure is not None:
            raise failure

    def waited(self, spec: dict, rec: dict, log: Path) -> None:
        """Overlapped validation: a generation child that went on to its work named, once, the marker it waited
        for (that of the job dispatched before it, in its own attempt) with the marker's digest."""
        if not self.overlap or spec["kind"] != "generation":
            return
        after = rec["request"]["after"]
        said = [x for x in log.read_text().splitlines() if x.startswith(f"{self.TAG}_VALIDATED ")]
        expected = {"after": after, "marker": None if after is None else sha(marker_path(self.run, after, rec["attempt"]))}
        check(len(said) == 1 and json.loads(said[0].partition(" ")[2]) == expected, "validated before use")

    def markers(self) -> dict[str, str]:
        """Overlapped validation, at the end: every marker is a pass of one of this run's sealed generations in an
        attempt of the run, holding that generation's seal and the digest of the row this walk's own validation
        gives it; and every generation this walk validated has one from the last attempt. Name -> digest."""
        last = len(self.attempts) - 1
        out: dict[str, str] = {}
        for q in sorted((self.run / VALIDATED).iterdir()):
            m = MARKER.match(q.name)
            if m is None or m["label"] not in self.validated or int(m["k"]) > last:
                raise ValueError(f"validation marker {q.name}")
            k, rec = int(m["k"]), read(regular(q))
            check(set(rec) == MARKER_FIELDS
                  and {x: rec[x] for x in ("label", "attempt", "seal", "row")}
                  == {"label": m["label"], "attempt": k, **self.validated[m["label"]]}
                  and type(rec["begin"]) is int and type(rec["end"]) is int
                  and self.attempts[k]["mono"] <= rec["begin"] <= rec["end"], f"validation marker {q.name}")
            out[q.name] = sha(q)
        check({f"{x}_a{last:02d}.json" for x in self.validated} <= set(out), "validation markers of the last attempt")
        return out

    def skipped(self, spec: dict) -> bool:
        return spec["kind"] == "generation" and spec["line"] in self.stopped

    def begun(self) -> dict[str, list[dict]]:
        """Every line's audited generations before the first planned job: none, but in a continued run (scripts/vp_control.py)."""
        return {line: [] for line in self.si["lines"]}

    def finish(self) -> dict:
        results = self.begun()
        identity: dict = dict(self.si.get("identity_played", {}))
        prepared: dict = {}
        for index, spec in enumerate(self.plan):
            if self.pending is not None and not self.overlaps(spec):
                self.settle()
            if self.skipped(spec):
                continue
            if spec["kind"] == "generation" and not prepared:
                prepared = self.prepared()
            try:
                ns = self.job(index)
            except Exception as exc:
                self.settle(str(exc))  # overlapped: the validation of the job before decides first, as it did before the dispatch
                raise
            if self.overlap and self.live and spec["kind"] == "generation":
                # Applied by watch, while the next job starts; that job's child does no work before the marker.
                check(self.pending is None, "the validation of the job before is still pending")
                self.pending = Validation(spec, ns, results, self.audit)
            else:
                out = self.post(spec, results)
                out["ns"] = ns
                if spec["kind"] == "identity":
                    identity = out
                self.report(spec, out)
            self.previous = spec["label"] if spec["kind"] == "generation" else None
        self.settle()
        for line in self.si["lines"]:
            last = self.stopped[line] if line in self.stopped else vn_checks.fork(self.si, line) + self.si["n"][line]
            expected = {f"gen_{g:04d}" for g in range(last + 1)}
            check({p.name for p in (self.run / line / "loop").glob("gen_*")} == expected, "generation roster")
        check({p.name for p in (self.run / "identity").iterdir()} == ({IDENTITY_LABEL} if any(j["kind"] == "identity" for j in self.plan) else set()), "identity roster")
        check({p.name for p in self.jobs.iterdir()} == {r["name"] + ext for r in self.trace for ext in (".json", ".log")},
              "job roster")
        check(not os.path.lexists(self.run / "active.json"), "open request")
        check(stopped_lines(self.run, self.CHECKS.LINES, self.CHECKS.CONTROL) == self.stopped, "stopped-line records")
        return {
            "start": self.start_hash,
            "prepared": sha(self.run / "prepared.json"),
            "attempts": [sha(self.run / "attempts" / f"{k:02d}.json") for k in range(len(self.attempts))],
            "jobs": self.trace,
            "identity": identity,
            "generations": results,
            "stopped": self.stopped,
            **({"validated": self.markers()} if self.overlap else {}),
        }


def resignation_rows(rows: list[dict]) -> list[dict]:
    """The generations the false-resignation stop counts: all but a first generation after an empty start with carried
    games, which finishes its shortest games first (scripts/carry_checks.py). A closed collect's row has no such key."""
    return [r for r in rows if not r.get("first_after_empty_start")]


HEALTH = ("line", "generation", "games", "rows", "resigned", "played_out", "wrong", "wilson_lower", "probe_kl",
          "ema_nll", "ema_ce", "value_ratio", "updates", "collect_wall_s", "train_wall_s", "lever")


def health(row: dict, free: int) -> dict:
    """Cheap per-generation values for the log, from the checked row: the line, collect and learn seconds, and
    what the lever check observed. Decides nothing."""
    return {**{k: row[k] for k in HEALTH}, "ns": row["ns"], "free_gib": round(free / GIB, 1)}


# ── Claim, resume and recount ──────────────────────────────────────────────


def first_unsealed(run: Path, kind: type[Run] = Run) -> dict | None:
    """The first planned job without a sealed record (records only; the walk validates)."""
    stopped = stopped_lines(run, kind.CHECKS.LINES, kind.CHECKS.CONTROL, kind.unfinished(run))
    for spec in kind.planned(read(run / "start.json")):
        if spec["kind"] == "generation" and spec["line"] in stopped:
            continue
        ok = False
        for p in (run / "jobs").glob(f"{glob_escape(spec['label'])}_a*_*.json"):
            m = RECORD.match(p.name)
            if m and m["label"] == spec["label"] and sealed(read(regular(p))):
                ok = True
        if not ok:
            return spec
    return None


def move_aside(run: Path, k: int, kind: type[Run] = Run) -> list[str]:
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

    spec = first_unsealed(run, kind)
    finished = spec is not None and finished_output(run, spec)
    move(run / "active.json")
    for log in sorted((run / "jobs").glob("*.log")):
        m = RECORD.match(log.name)
        keep = finished and spec is not None and m is not None and m["label"] == spec["label"]
        if not log.with_suffix(".json").exists() and not keep:
            move(log)
    for q in kind.unfinished(run):
        move(q)
    if not (run / "prepared.json").exists():
        for name in ("prepared.pending", *read(run / "start.json")["lines"]):
            move(run / name)
    if spec is not None and not finished:
        move(job_dest(run, spec))
        if spec["kind"] == "generation":
            loop, g = run / spec["line"] / "loop", spec["generation"]
            move(loop / "dup_sketch" / f"through_gen_{g:04d}.npz")
            move(loop / "openings_seen" / f"through_gen_{g:04d}.npy")
    return moved


def execute(si: dict, kind: type[Run] = Run) -> int:
    run = Path(si["run"])
    try:
        data = kind(si, True).finish()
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
    check(vn_checks.SMOKE_CONFIRMED is True,
          "the pre-launch amendment is provisional: the claim waits for its confirmation (vn_checks.SMOKE_CONFIRMED)")
    feeds = vn_checks.parent_feeds_levers(a["parent"])  # refuses before the permit is used
    print("parent feeds the levers " + json.dumps(feeds, sort_keys=True), flush=True)
    si = start(a, os.getpid(), time.time_ns(), time.monotonic_ns(), boot_id())
    jobs = plan_of(si)
    need = claim_bytes(jobs, a["lineage_bytes"])
    print(f"lines {a['lines']} from VK's {a['source']}; generations {a['n']}", flush=True)
    print(f"claim needs {need / GIB:.1f} GiB free: {len(a['lines'])} lineage copies of "
          f"{sum(a['lineage_bytes'].values()) / GIB:.2f} GiB in all, {len(jobs) - 1} generation jobs, the identity "
          f"collect and the {RUN_FLOOR // GIB} GiB floor", flush=True)
    check(shutil.disk_usage(run.parent).free >= need, f"claim needs {need / GIB:.1f} GiB free")
    return open_run(si, argv)


def open_run(si: dict, argv: list[str], kind: type[Run] = Run) -> int:
    """Use the permit, make the run directory with its start record and first attempt, and execute the schedule."""
    run = Path(si["run"])
    with Path(si["permit"]).with_suffix(".used").open("x"):
        pass
    run.mkdir(mode=0o700)
    lock = (run / "supervisor.lock").open("x")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    write(run / "start.json", si)
    for name in ("jobs", "identity", "attempts", "aside", *([VALIDATED] if si.get("overlap_validation") else [])):
        (run / name).mkdir()
    att = {"k": 0, "pid": si["pid"], "wall": si["wall"], "mono": si["mono"], "boot": si["boot"], "argv": argv,
           "start": sha(run / "start.json"), "aside": []}
    write(run / "attempts/00.json", att)
    return execute(si, kind)


def resume(a: dict, start_sha: str, argv: list[str], kind: type[Run] = Run) -> int:
    run = Path(a["run"])
    check(sha(run / "start.json") == start_sha, "external start seal")
    si = read(run / "start.json")
    check(si == start(a, si["pid"], si["wall"], si["mono"], si["boot"]), "start record")
    check(Path(a["permit"]).with_suffix(".used").exists(), "unclaimed permit")
    for name in ("end.json", "stopped.json", "closed.json"):
        check(not os.path.lexists(run / name), f"finished run ({name})")
    lock = (run / "supervisor.lock").open("r")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise ValueError("another supervisor holds the run") from exc
    check(not survivors(run), "a process from an earlier attempt still names the run")
    k = len(attempts(run))
    check(k < 100, "the run has used its 100 attempts")  # a hundred-and-first record would leave a roster that nothing reads any more
    check(time.time_ns() + RESERVE_S["generation"] * NS < si["deadline"], "budget exhausted")
    aside = move_aside(run, k, kind)
    write(run / "attempts" / f"{k:02d}.json", new_attempt(k, argv, start_sha, aside))
    return execute(si, kind)


def continue_from(run: Path, si: dict, line: str) -> dict:
    """The boundary a later run starts from if ``line`` is continued: its last generation in this run's own root,
    with all of its state (the loop holds the replay window, presentation ledger, opening cursor and dup sketch
    beside it), and the train settings it carries beyond the parent's."""
    g = si["base"] + si["n"][line]
    gen = run / line / "loop" / f"gen_{g:04d}"
    return {"line": line, "source": si["source"][line], "w_wdl": si["w_wdl"][line],
            "settings": {**si["common"], **si["levers"][line]},
            "collect": vn_checks.added_collect(line), "generation": g, "loop": str(run / line / "loop"),
            "raw_and_optimizer": str(gen / "train/model.pt"), "ema": str(gen / "train/weight_average_state.pt"),
            "playing_average": str(gen / "train/model_avg.pt"), "seal": sha(gen / "phase.json")}


def games_digest(path: Path) -> str:
    """The games a collect played, as one digest: every game's record in file order, without the ``short_value``
    entry that a collect storing the short-term value target adds to each (#2052)."""
    h = hashlib.sha256()
    for raw in path.read_text().splitlines():
        game = json.loads(raw)
        game.pop(vn_checks.SHORT_RECORD, None)
        h.update((json.dumps(game, sort_keys=True) + "\n").encode())
    return h.hexdigest()


def first_generation_games(run: Path, si: dict) -> dict:
    """Generation B+1's games (``games_digest``), per line, grouped by VK source line. Lines of one source start from the same
    playing average, opening cursor and seeds, and T's collect setting changes what a row stores, never a game: so
    within a group the first collects are the same job and their digests must be equal. H searches deeper and is
    in no group. Reported, decides nothing."""
    g = si["base"] + 1
    groups: dict[str, dict[str, str]] = {}
    for line in si["lines"]:
        if line != "H":
            digest = games_digest(run / line / "loop" / f"gen_{g:04d}" / "collect" / COLLECT["games"])
            groups.setdefault(si["source"][line], {})[line] = digest
    return {"generation": g, "by_source": groups, "equal": all(len(set(v.values())) == 1 for v in groups.values())}


def elapsed(end: dict) -> dict[str, dict]:
    """Per line: cumulative elapsed seconds of the jobs that produced its sealed generations, and of lost work."""
    out = {}
    for line, row in vn_checks.elapsed_by_line(end["jobs"], list(end["generations"])).items():
        out[line] = {"job_s": None if row["job_ns"] is None else row["job_ns"] / NS,
                     "generations": row["generations"], "lost_s": row["lost_ns"] / NS}
    return out


def recount_end(a: dict, seal: str, kind: type[Run] = Run) -> tuple[dict, dict]:
    """The (start, end) records of a sealed run after replaying every one of its checks against the end seal."""
    run = Path(a["run"])
    check(sha(run / "end.json") == seal, "external end seal")
    end = read(run / "end.json")
    si = read(run / "start.json")
    check(si == start(a, si["pid"], si["wall"], si["mono"], si["boot"]), "start record")
    check(not os.path.lexists(run / "stopped.json"), "stopped run")
    data = kind(si, False).finish()
    check(tc.digest(dict(**data, wall=end["wall"], mono=end["mono"])) == tc.digest(end), "inconsistent execution")
    check(end["wall"] <= si["deadline"] or "closed" in end, "budget")  # a person may close a run after its time
    check(sha(run / "end.json") == seal, "seal changed")
    return kind.counted(si, run), end


def recount(a: dict, seal: str) -> dict:
    run = Path(a["run"])
    si, end = recount_end(a, seal)
    return {
        "decides": "nothing: each arm is read against its control on the registered Stockfish panel after the end seal",
        "parent": si["parent"],
        "continue_from": {line: continue_from(run, si, line) for line in si["lines"] if line not in end["stopped"]},
        "lines": {"source": si["source"], "n": si["n"], "winner": si["parent"]["winner"], "pair": si["parent"]["pair"]},
        "elapsed": elapsed(end),
        "first_generation_games": first_generation_games(run, si),
        "seal": seal,
        **accounting(si, end),
    }


def accounting(si: dict, end: dict) -> dict:
    """Every line's health rows and the run's recorded job time by kind, from its sealed end record."""
    jobs = end["jobs"]
    return {
        "stopped_lines": end["stopped"],
        "health": {line: [{k: r[k] for k in HEALTH} for r in rows] for line, rows in end["generations"].items()},
        "identity": end["identity"],
        "attempts": len(end["attempts"]),
        "job_ns": sum(r["ns"] for r in jobs if r["code"] == 0),
        "refusal_ns": sum(r["ns"] for r in jobs if r["code"] == 8),
        "refusals": len([r for r in jobs if r["code"] == 8]),
        "refusal_wait_ns": sum(r["wait_ns"] for r in jobs),
        "interrupted_ns": sum(r["ns"] for r in jobs
                              if r["interrupted"] and r["interrupted"] != "failed" and r["recovered"] is None),
        "failed_ns": sum(r["ns"] for r in jobs if r["interrupted"] == "failed"),
        "replays": len([r for r in jobs if r["interrupted"] == "failed"]),
        "replayed_jobs": [r["name"] for r in jobs if r["interrupted"] == "failed"],
        "recovered_jobs": {r["name"]: r["recovered"] for r in jobs if r["recovered"] is not None},
        "recovered_ns": sum(r["ns"] or 0 for r in jobs if r["recovered"] is not None),
        "wall_ns": end["wall"] - si["wall"],
    }


def command(this: Any) -> int:
    """The three registered commands, for the supervisor module ``this`` (VN's own, or scripts/vo_control.py): its
    ``authorization``, ``canonical``, ``claim``, ``recount`` and ``Run``."""
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("action", choices=("run", "resume", "verify"))
    p.add_argument("--permit", required=True, type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--start-sha256")
    p.add_argument("--end-sha256")
    args = p.parse_args()
    a = this.authorization(args.permit, args.sha256)
    if args.action == "verify":
        check(bool(args.end_sha256), "missing end seal")
        print(json.dumps(this.recount(a, args.end_sha256), sort_keys=True, allow_nan=False))
        return 0
    argv = this.canonical(args.action, str(args.permit), args.sha256, args.start_sha256)
    check(sys.orig_argv[1:] == argv and args.end_sha256 is None, "noncanonical invocation")
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupted)
    if args.action == "run":
        check(args.start_sha256 is None, "noncanonical invocation")
        return this.claim(a, argv)
    check(bool(args.start_sha256), "missing start seal")
    return resume(a, args.start_sha256, argv, this.Run)


def main() -> int:
    return command(sys.modules[__name__])


if __name__ == "__main__":
    sys.exit(main())
