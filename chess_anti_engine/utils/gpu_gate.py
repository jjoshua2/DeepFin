"""Refuse an ACCIDENTAL GPU launch beside a running GPU job.

Purpose. On 2026-11-21 an agent-run launcher reached the GPU beside a live job, twice. GPU
out-of-memory in the live job is the failure that has actually happened. A launcher calls this gate
before it starts any GPU work: before importing torch where it can, and always before the first
child process that uses the GPU.

This is NOT a security control. It cannot authenticate anyone. It is designed to be cheap to pass
deliberately and impossible to pass by accident. There is exactly ONE override: the per-invocation
flag ``--allow-busy-gpu REASON``, or its environment twin ``CAE_ALLOW_BUSY_GPU=REASON`` for
wrappers that cannot pass flags. The reason must be non-empty, and the gate prints one loud stderr
line with the reason and what it saw. The owner's engine checks beside training, and an arena inside
an operator pause window, both pass the flag with a reason. Agents' briefs forbid them the flag.
That is a rule, not a mechanism.

The rule is the operator GPU check's rule (``operator_gpu_check.sh`` / ``gpu_guard.sh`` v3 /
``gpu_scan.sh`` v4 in the experiment banks), with two changes. There is no mandatory baseline file. And
the processes are looked at first: when they refuse, the card is not asked, because beside a card at work
``nvidia-smi`` may take minutes to answer, and the job there may wait behind it. When they do not, all
clauses run, the process scan once more after the card's answers. Every probe fails closed:

* **Memory.** Every ``nvidia-smi --query-gpu=memory.used`` line is an integer <= the ceiling.
  The ceiling is ``idle_mib + 512`` from ``~/chess-artifacts/operations/GPU_IDLE_BASELINE``
  (``idle_mib=<int>``, <= 4,096) when that file exists, else ``DEFAULT_MEMORY_CEILING_MIB``
  (derivation at the constant). ``--query-compute-apps`` is NOT used: under WSL2 it does not
  list another process tree, so a launcher that checked only it was blind to the live run.
* **Utilisation.** ``nvidia-smi --query-gpu=utilization.gpu``: 5 samples one second apart,
  every line an integer, maximum < 10 %. A pass takes all 5; the first sample at or above
  10 % refuses at once (later samples cannot lower a maximum).
* **Process scan** (same uid; the caller's ancestors and descendants are excluded, so a sibling
  copy of the same launcher still refuses):
  - its argv is a GPU entry point (:mod:`chess_anti_engine.utils.gpu_entry_points`; the
    list is generated and kept in the repo, and ``tests/test_gpu_gate_coverage.py`` holds it
    to the code). A process whose exec environment holds exactly ``CUDA_VISIBLE_DEVICES=``
    (empty) is exempt from this clause only;
  - it holds the GPU device open: any fd that stats to a character device with the rdev of
    ``/dev/dxg`` (WSL2) or ``/dev/nvidia*``. This catches any CUDA process once its context
    exists, whatever its name;
  - its fds cannot be read, so the device clause cannot be checked
    (``/usr/bin/ssh-agent`` and ``/usr/bin/gpg-agent`` are allowlisted).

Memory and utilisation cannot see a job that is still loading. During that phase the process scan
is the defence, and its first two clauses would miss a job whose name nobody has listed and which has not
opened the device yet: a tool reads its rows for seconds before torch does. So :func:`require_gpu_idle`
opens the device itself as soon as a launch has passed, and keeps it open until the process ends
(:func:`hold_gpu_device`). Then it scans the processes once more: of two launches that looked at the same
moment, the one that holds the device last sees the other. That one is refused and lets go; when each sees
the other, both are, and one of them has to be started again. Every later launch is refused, whatever the
first one is called, also by the gate of an older checkout. The list of names is needed only for programs
that run without this rule: those of older checkouts, shell launchers (the gate of ``scripts/gpu_gate.sh``
ends with its pass) and programs that call no gate.

**Sharing with foreign jobs (off by default).** The owner can allow this repository's launches to share the card with
jobs that are not this repository's. It takes both of these:

* the launcher asks for it at its own call and states the free GPU memory it needs (``shared_need_mib``). A launcher that
  does not ask is refused as the rule above says, whatever the file holds: all timing tools, clocked games, the older loops;
* the file ``~/chess-artifacts/operations/GPU_SHARING_ALLOWED``. Its first line is a calendar date (``YYYY-MM-DD``) that is not
  in the future and at most ``SHARING_DAYS`` days old; ``min_free_mib=<int>`` after it raises the need of every launcher and
  cannot lower one. Every further line, at least one, names a folder of foreign jobs: ``foreign=<absolute folder>``. Anything
  else in the file, and a folder that may not be named (:func:`foreign_folder`), means off, and the gate says so.

Without both, nothing in this gate behaves differently. With them, a launch that the rule above would refuse passes with
``OK shared`` when all of this holds:

* no GPU entry point of this repository is running (the argv clause, unchanged);
* every process that holds the device is foreign, and is named in a note. Foreign is only a process whose working folder or a
  loaded file lies in a named folder, and that shows no evidence of being this repository's (:func:`own_evidence`).
  Every other process counts as this repository's, one whose fds cannot be read with them;
* the free GPU memory (``--query-gpu=memory.free``) covers the need. The idle ceiling does not apply, but memory above it with no
  foreign process on this host still refuses: nobody could be named. Beside a foreign process that check is void: a game on
  the Windows side is then not recognised;
* utilisation is readable. It is reported and does not refuse.

Whether a foreign process uses the card or merely holds the device open cannot be told: this host shows memory and
utilisation for the whole card only. A shared pass therefore says whether the whole card was idle at that moment
(``card_idle``: the memory and utilisation clauses hold), or that it is in use, by whom cannot be told. The gate looks
once: a process that only holds the device can begin to use it a second later.

An idle card that nobody holds still passes with ``OK``. The override is untouched, and is not needed for a shared pass.

**Multi-process launches.** A launcher that starts K GPU processes gates ONCE in the parent. On a
pass, the gate exports ``CAE_GPU_GATE_PASSED=<pid>:<tool>`` (``<pid>:<tool>:allowed`` after an override,
so each child prints the override line too; ``<pid>:<tool>:shared`` after a shared pass, which each child's line says). A child whose ancestor chain (read from ``/proc``, not
trusted from the variable) contains that pid as a strict ancestor other than init passes with
``OK inherited``. A forged or stale value, pid 1, or the process's own pid is ignored, and the full
check runs. So it does for a child of a shared pass that states no need of its own: it may not share.
A parent that starts its children one after the other, over half an hour, looks at the card again before each
further one (:func:`still_alone`); ``scripts/rl_run_block.py`` does. Only that look lets a query by the system's own
``nvidia-smi`` be (:func:`card_query`): beside a card at work one holds the device until the driver answers, which took up to
three minutes, and it computes nothing. The full check refuses it like any other holder, and its caller asks again.
Only that look, too, gives a process whose fds cannot be read ``LOOK_AGAIN_S`` seconds. If it has ended by then, it is gone. If its
fds can be read by then, it is judged by them. If the kernel is still ending it (:func:`_in_its_end`), it is let be and named: it runs
no code any more. One that lives and stays unreadable refuses.

**No-GPU host.** With no ``/dev/dxg`` / ``/dev/nvidia*`` character device AND no ``nvidia-smi``
on PATH, there is no GPU and so no job to protect: ``OK no-gpu`` (CI, CPU-only hosts). Either one
present without the other is a broken probe and refuses.

**CPU short-circuit.** A process whose own environment holds exactly ``CUDA_VISIBLE_DEVICES=``
(empty), or whose resolved device is exactly ``cpu``, cannot reach the card. It passes with ``OK cpu-only``
without probing.

Exit codes (CLI and :func:`require_gpu_idle`): 0 pass, 8 refused (with the reason), 2 usage
error (an empty override reason, a bad ``--for-pid``). Live-run infrastructure (``scripts/train.sh``
and everything it starts) never calls this gate. The gate counts those processes as busy, which is
the point.

Test seam ``CAE_GPU_GATE_TEST=1``. It only makes the gate stricter or stops the program: it probes
even under ``CUDA_VISIBLE_DEVICES=`` (empty) or a cpu device, asks the card also when a process refuses,
reports whether torch is imported at the decision, and exits 97 right after a pass. The take-effect tests use it so that no gated tool runs past its
gate.
"""

from __future__ import annotations

import argparse
import datetime
import os
import re
import shutil
import site
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chess_anti_engine.utils.gpu_entry_points import GPU_ENTRY_POINT_NAMES

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_REFUSED = 8
EXIT_TEST_PASSED = 97

FLAG = "--allow-busy-gpu"
ENV_ALLOW = "CAE_ALLOW_BUSY_GPU"
ENV_PASSED = "CAE_GPU_GATE_PASSED"
ENV_TEST = "CAE_GPU_GATE_TEST"
MARKER_ALLOWED = "allowed"  # suffix on the marker when the parent passed by override
MARKER_SHARED = "shared"  # suffix on the marker when the parent passed beside foreign GPU processes
BASELINE_FILE = "~/chess-artifacts/operations/GPU_IDLE_BASELINE"
SHARING_FILE = "~/chess-artifacts/operations/GPU_SHARING_ALLOWED"
SHARING_DAYS = 14  # a forgotten file ends by itself
OWN_FOLDER = "chess-artifacts"  # under home: this repository's runs, banks and environments
# Folders in which every program has files: no foreign job is told by them.
SYSTEM_FOLDERS = frozenset({"bin", "boot", "dev", "etc", "lib", "lib64", "proc", "root", "run", "sbin", "sys", "usr", "var"})

IDLE_MARGIN_MIB = 512
BASELINE_SANITY_CAP_MIB = 4096
# Default memory ceiling = the largest idle ``memory.used`` banked on this machine + the operator
# rule's 512 MiB margin. Measured, not round. Idle readings banked so far:
#   - 3,382 MiB: gpu_guard.sh v3 header (rl-run1-gen2 bank), 30 one-second samples, min = max,
#     utilisation 0-1 %, recorded as "this machine's IDLE baseline"; mem_20261122/RESULT.md
#     (rl-run1-root-full-width.opdiag) calls ~3,382 the "usual idle";
#   - 2026-11-22: 2,398 and 2,181 MiB (the gen-2 GPU_RELEASED_BY_OPERATOR lines); 2,145-2,169
#     (opdiag chunk_meas_20261122/log.txt); 1,021-1,276 (mem_wide*_20261122); 1,138 (mem_20261122).
# The idle level moves with the Windows desktop (WSL2), so the default takes the maximum, 3,382,
# giving 3,894. The live run alone holds tens of GB (22,104 MiB recorded 2026-11-21), far above
# this ceiling. Write GPU_IDLE_BASELINE to tighten it on a given day.
OBSERVED_IDLE_MAX_MIB = 3382
DEFAULT_MEMORY_CEILING_MIB = OBSERVED_IDLE_MAX_MIB + IDLE_MARGIN_MIB
UTIL_SAMPLES = 5
UTIL_LIMIT_PCT = 10  # refuse at >= this
SETTLE_READINGS = 5  # of the memory in use, between two children of one launch (still_alone)
FD_UNREADABLE_ALLOW = frozenset({"/usr/bin/ssh-agent", "/usr/bin/gpg-agent"})
# What ``nvidia-smi`` may be asked for as a query that ends by itself (card_query): no loop, no subcommand such as dmon, no setting.
QUERY_PROGRAM = "nvidia-smi"
_QUERY_ARGUMENT = re.compile(r"--query-[a-z-]+=.+|--format=.+|--id=.+|-q|--query|-L|--list-gpus")
# The gate's own CLI is a chess_anti_engine module but is not GPU work.
_NOT_GPU_MODULES = frozenset({"chess_anti_engine.utils.gpu_gate"})
_SMI_TIMEOUT_S = 20


class GateUsageError(ValueError):
    """An override given with an empty reason, or another invalid gate argument."""


@dataclass
class Seams:
    """Where the gate reads the world; tests replace these, production uses the defaults."""

    proc_root: Path = Path("/proc")
    dev_root: Path = Path("/dev")
    home: Path | None = None
    uid: int | None = None
    pid: int | None = None
    nvidia_smi: Callable[[Sequence[str]], str] | None = None
    sleep: Callable[[float], None] = time.sleep
    gpu_rdevs: Callable[[], set[int]] | None = None  # default: gpu_device_rdevs(dev_root)
    fd_stat: Callable[[Path], Any] = os.stat  # anything with st_mode / st_rdev
    today: Callable[[], datetime.date] = datetime.date.today  # the sharing policy's date is judged by it


@dataclass
class GateDecision:
    code: int
    status: str  # OK | OK shared | OK cpu-only | OK no-gpu | OK inherited | OK allowed | REFUSED
    reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    marker: str | None = None  # CAE_GPU_GATE_PASSED value to export on a pass
    device: str | None = None  # the GPU device file that the process holds open after a pass to the card
    # The process scan once more, for a pass that found nobody (or foreign jobs only): the reason to refuse, or None.
    look_again: Callable[[], str | None] | None = field(default=None, repr=False, compare=False)
    # What a pass that probed the card saw: memory_used_mib, utilisation_pct, foreign (the named foreign processes)
    # and, when shared, memory_free_mib, need_mib and card_idle (the memory and utilisation clauses hold).
    readings: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.code == EXIT_OK

    @property
    def shared(self) -> bool:
        """This pass, or the parent's that it was inherited from, was beside foreign GPU processes."""
        return self.passed and (self.marker or "").endswith(":" + MARKER_SHARED)


# ---------------------------------------------------------------- probes


def _run_smi(args: Sequence[str]) -> str:
    out = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=_SMI_TIMEOUT_S, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"nvidia-smi {' '.join(args)} exited {out.returncode}")
    return out.stdout


def _int_lines(text: str, what: str) -> list[int]:
    lines = [ln.strip() for ln in text.replace("\r", "").splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"nvidia-smi printed no {what} line")
    values = []
    for ln in lines:
        if not ln.isdigit():
            raise RuntimeError(f"unreadable GPU {what} line {ln!r}")
        values.append(int(ln))
    return values


def memory_ceiling(home: Path) -> tuple[int, str]:
    """Return (ceiling MiB, where it came from). Raises RuntimeError on a malformed baseline file."""
    path = home / BASELINE_FILE.removeprefix("~/")
    if not path.exists():
        return DEFAULT_MEMORY_CEILING_MIB, (
            f"default: max banked idle {OBSERVED_IDLE_MAX_MIB} + {IDLE_MARGIN_MIB}; no {BASELINE_FILE}"
        )
    tokens = [t for t in path.read_text().split() if t.startswith("idle_mib=")]
    value = tokens[0].removeprefix("idle_mib=") if tokens else ""
    if not value.isdigit():
        raise RuntimeError(f"{BASELINE_FILE} carries no integer idle_mib=<MiB> ({value!r})")
    idle = int(value)
    if idle > BASELINE_SANITY_CAP_MIB:
        raise RuntimeError(f"{BASELINE_FILE} idle_mib {idle} > {BASELINE_SANITY_CAP_MIB} (sanity cap)")
    return idle + IDLE_MARGIN_MIB, f"{BASELINE_FILE} idle_mib={idle} + {IDLE_MARGIN_MIB}"


@dataclass(frozen=True)
class Sharing:
    """The owner's leave to share the card with foreign jobs, for one launch (module text)."""

    need_mib: int  # the launcher's own need, or the file's number when that is larger
    dated: str
    folders: tuple[Path, ...]  # where the foreign jobs run from (real paths)


def sharing_policy(home: Path, need_mib: int, today: datetime.date) -> tuple[Sharing | None, str | None]:
    """(the policy for a launcher with this need, or None when it is off; what is wrong with the file, or None)."""
    try:
        text = (home / SHARING_FILE.removeprefix("~/")).read_text()
    except FileNotFoundError:
        return None, None
    except (OSError, ValueError) as exc:
        return None, f"sharing is off: {SHARING_FILE} cannot be read ({exc})"
    first, *rest = [x.strip() for x in text.strip().split("\n")]
    m = re.fullmatch(r"([0-9]{4}-[0-9]{2}-[0-9]{2})(?:[ \t]+min_free_mib=([0-9]{1,9}))?", first)
    if m is None:
        return None, (f"sharing is off: the first line of {SHARING_FILE} must hold a date (YYYY-MM-DD), min_free_mib=<int> after it "
                      f"if wanted, and nothing else; it holds {one_line(first)!r}")
    try:
        age = (today - datetime.date.fromisoformat(m[1])).days
    except ValueError:
        return None, f"sharing is off: the date in {SHARING_FILE} is not in the calendar: {m[1]}"
    if not 0 <= age <= SHARING_DAYS:
        return None, (f"sharing is off: the date in {SHARING_FILE}, {m[1]}, is "
                      + ("in the future" if age < 0 else f"more than {SHARING_DAYS} days old"))
    if not rest:
        return None, f"sharing is off: {SHARING_FILE} names no folder of foreign jobs (foreign=<absolute folder>, one a line)"
    folders = []
    for line in rest:
        try:
            key, _, named = line.partition("=")
            if key != "foreign":
                raise ValueError("a line after the first must be foreign=<absolute folder>")
            folders.append(foreign_folder(named, home))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return None, f"sharing is off: {SHARING_FILE} holds {one_line(line)!r}: {one_line(str(exc))}"
    return Sharing(max(need_mib, int(m[2] or 0)), m[1], tuple(folders)), None


def foreign_folder(named: str, home: Path) -> Path:
    """The real path of a folder that the owner names as one of foreign jobs. ValueError when it is not written out in full,
    does not exist, or is so wide that a process of this repository could have its working folder or a loaded file in it."""
    if not named.startswith("/") or os.path.normpath(named) != named or not named.isprintable() or set(named) & set("*?[]"):
        raise ValueError("it must be an absolute folder, written out in full")
    at = Path(os.path.realpath(named))
    if not at.is_dir():
        raise ValueError("there is no such folder")
    real_home = Path(os.path.realpath(home))
    if (len(at.parts) < 3 or at.parts[1] in SYSTEM_FOLDERS or os.path.ismount(at) or at.parent == Path("/home")
            or real_home.is_relative_to(at)):
        raise ValueError("it is a folder of the whole system or of a user")
    if at.is_relative_to(real_home) and at.relative_to(real_home).parts[0].startswith("."):
        raise ValueError("it is a hidden folder of the home folder, where programs of every kind keep files")
    if own := next((x for x in our_folders(home) if x.is_relative_to(at)), None):
        raise ValueError(f"this repository's {own} lies in it")
    if _own_path(str(at), "/", home):
        raise ValueError("it is this repository's")
    for x in [at, *(x for x in at.iterdir() if x.is_dir())]:
        if _holds_package(x) or any(map(_holds_package, x.glob("lib/python*/site-packages"))):
            raise ValueError(f"{x} is a checkout of this repository, or an environment that holds its package")
    return at


def our_folders(home: Path) -> list[Path]:
    """This repository's folders that can be listed: its runs, its checkouts, and this process's own runtime. A runtime
    elsewhere that does not hold our package is not known here; what runs from it is ours all the same, because it is foreign
    only from a folder that the owner names."""
    here = Path(__file__).resolve().parents[2]
    said = subprocess.run(["git", "-C", str(here), "worktree", "list", "--porcelain"], capture_output=True, text=True,
                          timeout=_SMI_TIMEOUT_S, check=False, env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")})
    checkouts = [Path(x.partition(" ")[2]) for x in said.stdout.splitlines() if x.startswith("worktree ")]
    if said.returncode or not checkouts:
        raise ValueError("the checkouts of this repository cannot be listed")
    return [Path(os.path.realpath(x)) for x in (home / OWN_FOLDER, here, *checkouts, sys.prefix, sys.base_prefix,
                                                site.getusersitepackages())]


def one_line(text: str) -> str:
    """Foreign text (a command line, the policy file) for a log whose lines are parsed: no line break, nothing unprintable."""
    return "".join(c if c.isprintable() else " " for c in text).strip()[:200]


def probe_free(smi: Callable[[Sequence[str]], str], sharing: Sharing) -> tuple[str | None, int]:
    """(reason or None, the least free memory of any card in MiB)."""
    try:
        free = min(_int_lines(smi(["--query-gpu=memory.free", "--format=csv,noheader,nounits"]), "free memory"))
    except Exception as exc:  # every probe fails closed
        return f"free memory probe failed: {exc}", 0
    if free < sharing.need_mib:
        return f"free GPU memory {free} MiB < {sharing.need_mib} MiB, which this launch needs to share the card", free
    return None, free


def probe_memory(smi: Callable[[Sequence[str]], str], home: Path, own_mib: int = 0) -> tuple[str | None, str]:
    """(reason or None, what it saw). ``own_mib``: what the caller's own processes hold there, on top of the idle card."""
    try:
        ceiling, source = memory_ceiling(home)
        if own_mib:
            ceiling, source = ceiling + own_mib, f"{source}, and {own_mib} of this launch's own"
        used = _int_lines(smi(["--query-gpu=memory.used", "--format=csv,noheader,nounits"]), "memory")
    except Exception as exc:  # every probe fails closed
        return f"memory probe failed: {exc}", "memory: unreadable"
    seen = f"memory.used {'/'.join(map(str, used))} MiB, ceiling {ceiling} MiB ({source})"
    worst = max(used)
    if worst > ceiling:
        return f"GPU memory.used {worst} MiB > ceiling {ceiling} MiB ({source})", seen
    return None, seen


def probe_utilisation(smi: Callable[[Sequence[str]], str], sleep: Callable[[float], None]) -> tuple[str | None, str]:
    # The clause is "max over UTIL_SAMPLES samples < UTIL_LIMIT_PCT", so the first sample at or
    # above the limit decides a refusal and later samples cannot change it. A pass still takes
    # every sample at the same spacing.
    peak = 0
    try:
        for i in range(UTIL_SAMPLES):
            peak = max(peak, *_int_lines(smi(["--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]), "utilisation"))
            if peak >= UTIL_LIMIT_PCT:
                return (f"GPU utilisation reached {peak} % at sample {i + 1}/{UTIL_SAMPLES} "
                        f"(needs < {UTIL_LIMIT_PCT} %)", f"utilisation {peak} % at sample {i + 1}/{UTIL_SAMPLES}")
            if i < UTIL_SAMPLES - 1:
                sleep(1.0)
    except Exception as exc:
        return f"utilisation probe failed: {exc}", "utilisation: unreadable"
    return None, f"utilisation max {peak} % over {UTIL_SAMPLES} samples"


def argv_entry_point(argv: Sequence[str]) -> str | None:
    """The matched GPU entry point for this argv, else None (gpu_scan.sh v4 argv semantics)."""
    if not argv:
        return None
    a0 = os.path.basename(argv[0])
    if a0 in GPU_ENTRY_POINT_NAMES:
        return a0
    rest = list(argv[1:])
    if a0.startswith("python"):
        while rest:
            a = rest[0]
            if a == "-m" or (a.startswith("-m") and len(a) > 2):
                mod = rest[1] if a == "-m" and len(rest) > 1 else a[2:]
                if mod.startswith("chess_anti_engine") and mod not in _NOT_GPU_MODULES:
                    return f"-m {mod}"
                # a listed script run as a module (python -m scripts.core_generation_bank_learner)
                if mod.split(".")[-1] + ".py" in GPU_ENTRY_POINT_NAMES:
                    return f"-m {mod}"
                return None
            if a.startswith("-c"):
                return None
            if a in ("-X", "-W"):
                rest = rest[2:]
                continue
            if a == "--":
                rest = rest[1:]
                break
            if a.startswith("-"):
                rest = rest[1:]
                continue
            break
    elif a0 in ("bash", "sh", "dash", "zsh", "dotnet"):
        while rest:
            a = rest[0]
            if a0 != "dotnet" and (a == "-c" or (a.startswith("-") and not a.startswith("--") and "c" in a[1:])):
                return None
            if a in ("-o", "+o"):
                rest = rest[2:]
                continue
            if a == "--":
                rest = rest[1:]
                break
            if a.startswith(("-", "+")):
                rest = rest[1:]
                continue
            break
    else:
        return None
    if rest and os.path.basename(rest[0]) in GPU_ENTRY_POINT_NAMES:
        return os.path.basename(rest[0])
    return None


_DEAD_STATES = frozenset({"Z", "X", "x"})  # zombie / dead: every fd has been released
# An exiting task drops its mm before it closes its fds and becomes a zombie; from that moment its cmdline
# reads empty and /proc/<pid>/fd is root-owned (EACCES for its own user). Poll this long for it to finish.
_EXIT_POLLS = 5
_EXIT_POLL_S = 0.02
# The look between two children of one launch (still_alone) ends a whole block when it refuses, so it waits longer. A process that is killed
# while the driver owes it an answer may need longer than any such wait: beside a card at work an answer took up to 203 s. Hence _in_its_end.
LOOK_AGAIN_S = 3.0
_LOOK_AGAIN_POLL_S = 0.1
_PF_EXITING = 0x4  # of a task's flags, the ninth field of /proc/<pid>/stat (include/linux/sched.h): set at the start of its end, and never taken back


def _proc_state(pdir: Path) -> str | None:
    """The one-letter scheduler state, or None if unreadable. In /proc/<pid>/stat it is the first field after
    the LAST ')' (comm may contain spaces and parentheses); /proc/<pid>/status `State:` is the fallback."""
    try:
        _, sep, tail = (pdir / "stat").read_text().rpartition(")")
        fields = tail.split()
        if sep and fields:
            return fields[0]
    except OSError:
        pass
    try:
        for line in (pdir / "status").read_text().splitlines():
            if line.startswith("State:"):
                return line.split()[1]
    except (OSError, IndexError):
        return None
    return None


def _is_zombie(pdir: Path) -> bool:
    """A zombie/dead process has released every fd (and its /proc fd dir reads EACCES), so it cannot hold the GPU.

    The leader's state alone is not enough: a thread-group leader that exited via pthread_exit / SYS_exit shows Z
    (empty cmdline, EACCES fd dir) while its other threads still hold the fd table. Dead only if EVERY task under
    /proc/<pid>/task is dead; an unreadable task dir fails closed."""
    if _proc_state(pdir) not in _DEAD_STATES:
        return False
    try:
        tasks = list((pdir / "task").iterdir())
    except FileNotFoundError:
        return True  # reaped since the state read
    except OSError:
        return False  # fail closed
    return all(_proc_state(t) in _DEAD_STATES for t in tasks)


def _exited_holding_nothing(pdir: Path, sleep: Callable[[float], None]) -> bool:
    """After EACCES on a pid's fds: True only if the pid is (or within ~0.1 s becomes) a zombie/dead task, or
    vanished. A live process whose fds are unreadable (non-dumpable, another user) stays False: fail closed."""
    for i in range(_EXIT_POLLS):
        if not pdir.exists() or _is_zombie(pdir):
            return True
        if i + 1 < _EXIT_POLLS:
            sleep(_EXIT_POLL_S)
    return False


def _in_its_end(pdir: Path) -> bool:
    """Every task of the process is dead, or the kernel is ending it. Then none of them runs code of its program again: it can start no work
    on the card. It may still hold the device, and memory there, until the kernel is done. Whatever cannot be read is no end.
    Two looks in a row have to agree: between the list of the tasks and the read of one of them a task may go, or hand on to a new one."""
    def ending(task: Path) -> bool:
        fields = (task / "stat").read_text().rpartition(")")[2].split()
        return fields[0] in _DEAD_STATES or bool(int(fields[6]) & _PF_EXITING)

    def look() -> bool:
        try:
            tasks = list((pdir / "task").iterdir())
            return bool(tasks) and all(ending(t) for t in tasks)
        except (OSError, IndexError, ValueError):
            return False

    before = look()
    for _ in range(5):
        now = look()
        if now == before:
            return now
        before = now
    return False


def _after_a_wait(pdir: Path, sleep: Callable[[float], None]) -> str | None:
    """What has become of a process whose fds could not be read, within ``LOOK_AGAIN_S``: ``gone`` (also a zombie), ``readable``, or ``ending``
    when it is there to the last and in its end. None: it lives, and its fds stay unreadable."""
    for _ in range(round(LOOK_AGAIN_S / _LOOK_AGAIN_POLL_S)):
        sleep(_LOOK_AGAIN_POLL_S)
        if not pdir.exists() or _is_zombie(pdir):
            return "gone"
        try:
            list((pdir / "fd").iterdir())
        except (FileNotFoundError, ProcessLookupError):
            return "gone"
        except OSError:
            continue
        return "readable"
    if _in_its_end(pdir):
        return "ending"
    return None if pdir.exists() else "gone"  # it may have gone since the last look


def _read_status(pdir: Path) -> tuple[int, int] | None:
    uid = ppid = None
    try:
        for line in (pdir / "status").read_text().splitlines():
            if line.startswith("Uid:"):
                uid = int(line.split()[1])
            elif line.startswith("PPid:"):
                ppid = int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    if uid is None or ppid is None:
        return None
    return uid, ppid


def _read_nul(path: Path) -> list[str] | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    return [s.decode("utf-8", "replace") for s in data.split(b"\0") if s]


def _cpu_only_environ(env_entries: Sequence[str] | None) -> bool:
    if env_entries is None:
        return False
    vals = [e for e in env_entries if e.startswith("CUDA_VISIBLE_DEVICES=")]
    return bool(vals) and all(e == "CUDA_VISIBLE_DEVICES=" for e in vals)


def _gpu_devices(dev_root: Path) -> dict[str, int]:
    """{device file: its rdev}, the one that every CUDA process opens first."""
    found = {}
    for path in [dev_root / "dxg", dev_root / "nvidiactl", *sorted(dev_root.glob("nvidia*"))]:
        try:
            st = os.stat(path)
        except OSError:
            continue
        if stat.S_ISCHR(st.st_mode):
            found[str(path)] = st.st_rdev
    return found


def gpu_device_rdevs(dev_root: Path) -> set[int]:
    return set(_gpu_devices(dev_root).values())


_HELD: list[int] = []  # the open GPU device of a process that passed


def _let_go() -> None:
    while _HELD:
        os.close(_HELD.pop())


def hold_gpu_device(path: str) -> None:
    """Open the GPU device and keep it open until this process ends: the mark by which every gate knows GPU work.

    It is this process's alone. A program that it starts does not get it, and a forked child closes it: a helper that
    outlives the launch must not hold up the next one."""
    if _HELD:
        return
    _HELD.append(os.open(path, os.O_RDONLY | os.O_CLOEXEC))  # as CUDA opens /dev/dxg
    os.register_at_fork(after_in_child=_let_go)


def process_table(proc_root: Path) -> dict[int, tuple[int, int]]:
    table = {}
    for pdir in proc_root.iterdir():
        if pdir.name.isdigit():
            st = _read_status(pdir)
            if st is not None:
                table[int(pdir.name)] = st
    return table


def ancestors(pid: int, table: Mapping[int, tuple[int, int]]) -> set[int]:
    seen: set[int] = set()
    q: int | None = pid
    while q and q not in seen:
        seen.add(q)
        q = table[q][1] if q in table else None
    return seen


def descendants(roots: set[int], table: Mapping[int, tuple[int, int]]) -> set[int]:
    out = set(roots)
    changed = True
    while changed:
        changed = False
        for p, (_, pp) in table.items():
            if p not in out and pp in out:
                out.add(p)
                changed = True
    return out


def _holds_package(folder: Path) -> bool:
    """A checkout of this repository, or the site-packages of an environment that holds its package."""
    return (os.path.isdir(folder / "chess_anti_engine")
            or (folder.name == "site-packages" and next(folder.glob("chess_anti_engine-*"), None) is not None))


def _own_path(path: str, cwd: str, home: Path) -> bool:
    """Whether a path (relative ones: from ``cwd``) lies in a checkout of this repository, in an environment that holds its package
    or in the folder of its runs."""
    at = Path(os.path.normpath(os.path.join(cwd, path)))
    folders = [at, *at.parents]
    return (any(own in folders for own in {home / OWN_FOLDER, Path(os.path.realpath(home / OWN_FOLDER))})
            or any(_holds_package(d) for d in folders))


def own_evidence(pdir: Path, argv: Sequence[str], table: Mapping[int, tuple[int, int]], home: Path,
                 folders: Sequence[Path]) -> str | None:
    """Why a process counts as this repository's; None: it is foreign. Evidence that it is ours: an entry point, the package's
    name or a path of ours (:func:`_own_path`) in the command line; an entry point among the ancestors; the working folder, the
    executable, ``PYTHONPATH``, ``VIRTUAL_ENV`` or a loaded file of ours; a ``CAE_*`` variable. Without any it is still ours
    unless its working folder or a loaded file lies in one of ``folders``, which the owner names (real paths)."""
    if not argv:
        return "its command line is empty"
    if hit := argv_entry_point(argv):
        return f"it is {hit}"
    if any("chess_anti_engine" in a for a in argv):
        return "its command line names this repository's package"
    for a in ancestors(int(pdir.name), table) - {int(pdir.name)}:
        if hit := argv_entry_point(_read_nul(pdir.parent / str(a) / "cmdline") or []):
            return f"its ancestor pid {a} is {hit}"
    try:
        links = {what: os.readlink(pdir / name) for what, name in (("working directory", "cwd"), ("executable", "exe"))}
        environ = (pdir / "environ").read_bytes().decode("utf-8", "replace").split("\0")
        maps = (pdir / "maps").read_bytes().decode("utf-8", "replace")
    except OSError as exc:
        return f"whose it is cannot be told ({exc})"
    cwd = links["working directory"]
    for what, link in links.items():
        if link.endswith(" (deleted)"):
            return f"its {what} was deleted, so whose it is cannot be told"
        if _own_path(link, "/", home):
            return f"its {what} is this repository's ({link})"
    if name := next((e.partition("=")[0] for e in environ if e.startswith("CAE_")), None):
        return f"its environment holds {name}"
    for name in ("PYTHONPATH", "VIRTUAL_ENV"):
        paths = next((e.partition("=")[2] for e in environ if e.startswith(f"{name}=")), "").split(":")
        if any(p and _own_path(p, cwd, home) for p in paths):
            return f"its {name} is this repository's"
    if "/chess_anti_engine/" in maps:
        return "it has loaded an extension of this repository's package"
    # A script copied elsewhere and run by one of our environments: the executable is the system's Python, and the
    # libraries it has loaded (torch first of all) are the environment's.
    files = [x.split(None, 5)[5] for x in maps.splitlines() if len(x.split(None, 5)) == 6]
    loaded = sorted({os.path.dirname(x) for x in files if x.startswith("/")})
    for folder in loaded:
        if _own_path(folder, "/", home):
            return f"it has loaded files of this repository's ({folder})"
    words = [x for a in argv for x in (a, a.partition("=")[2]) if "/" in x]  # --out=/a/b names /a/b
    if own := next((x for x in words if _own_path(x, cwd, home)), None):
        return f"its command line names {own}"
    if not any(Path(x).is_relative_to(f) for x in (cwd, *loaded) for f in folders):
        return f"it runs in no folder that {SHARING_FILE} names (its working directory is {cwd})"
    return None


def card_query(pdir: Path, argv: Sequence[str], fd_stat: Callable[[Path], Any]) -> bool:
    """Whether this process is the system's own ``nvidia-smi`` and only asks once. By the file that it runs, which is root's and which nobody else may write: a
    program of the user's that has the name, or says it has, is none. Whatever cannot be read is no query."""
    try:
        name, file = os.readlink(pdir / "exe"), fd_stat(pdir / "exe")
    except OSError:
        return False
    return (os.path.basename(name) == QUERY_PROGRAM and stat.S_ISREG(file.st_mode) and file.st_uid == 0 and not file.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
            and all(_QUERY_ARGUMENT.fullmatch(a) for a in argv[1:]))


def probe_processes(seams: Seams, self_pid: int, uid: int, sharing: Sharing | None = None,
                    home: Path | None = None, foreign: list[str] | None = None, queries: list[str] | None = None) -> tuple[str | None, str, list[str]]:
    """(reason or None, what it saw, notes). While ``sharing`` is on, every foreign process that holds the device is named in
    ``foreign``, the caller's list, and does not refuse; the scan goes on to the last process. So is, in ``queries``, one that only
    asks the card something (:func:`card_query`), for a caller that gives this list. For such a caller a process whose fds cannot be read
    is looked at again (:func:`_after_a_wait`), and one that the kernel is still ending is named there too."""
    foreign = [] if foreign is None else foreign
    notes: list[str] = []
    rdevs = seams.gpu_rdevs() if seams.gpu_rdevs is not None else gpu_device_rdevs(seams.dev_root)
    if not rdevs:
        return ("cannot identify the GPU device (no character device at /dev/dxg or /dev/nvidia*)",
                "process scan: no GPU device", notes)
    try:
        table = process_table(seams.proc_root)
    except OSError as exc:
        return f"process scan failed: {exc}", "process scan: unreadable", notes
    mine = [p for p, (u, _) in table.items() if u == uid]
    if self_pid not in table:
        return "the process scan cannot see its own process", "process scan: incomplete", notes
    excluded = ancestors(self_pid, table) | descendants({self_pid}, table)

    def shares(pdir: Path, argv: list[str], what: str) -> tuple[bool, str]:
        """(whether sharing is on and the process is foreign: it is named; else, what to add to the refusal)."""
        if sharing is None:
            return False, ""
        why = own_evidence(pdir, argv, table, home or Path.home(), sharing.folders)
        if why is None:
            foreign.append(f"pid {pdir.name} {what}: {one_line(' '.join(argv))}")
        return why is None, "" if why is None else f" (not shared with: {one_line(why)})"

    todo, waited = [p for p in sorted(mine) if p not in excluded], set[int]()

    def let_be(pdir: Path, shown: str, exc: OSError) -> bool:
        """Whether the scan goes on past a process whose fds cannot be read: after a wait, once a process, and only for a caller that gives ``queries``."""
        if queries is None or not isinstance(exc, PermissionError) or int(pdir.name) in waited:
            return False
        waited.add(int(pdir.name))
        now = _after_a_wait(pdir, seams.sleep)
        if now == "readable":
            todo.append(int(pdir.name))  # judged once more, from its command line on
        elif now == "ending":
            queries.append(f"pid {pdir.name}: the kernel is ending it, and its fds cannot be read: {one_line(shown)}")
        return now is not None

    checked = 0
    for p in todo:  # it may grow by those that became readable
        pdir = seams.proc_root / str(p)
        argv = _read_nul(pdir / "cmdline")
        if argv is None:
            continue  # exited mid-scan
        # An empty cmdline (a process that rewrote its argv) is still fd-scanned: a name-less process
        # holding the GPU must not pass by hiding its name. Only a zombie (State: Z, no fds) is skipped.
        if not argv and _is_zombie(pdir):
            continue
        checked += p not in waited
        shown = " ".join(argv)[:200] if argv else "<empty cmdline>"
        exe = argv[0] if argv else ""
        hit = argv_entry_point(argv) if argv else None
        if hit:
            if _cpu_only_environ(_read_nul(pdir / "environ")):
                notes.append(f"pid {p} ({hit}) runs with CUDA_VISIBLE_DEVICES= (empty): exempt from the argv clause")
            else:
                return f"GPU work is running: pid {p} ({hit}): {shown}", f"process scan: pid {p} {hit}", notes
        fd_dir = pdir / "fd"
        try:
            fds = sorted(fd_dir.iterdir())
        except (FileNotFoundError, ProcessLookupError):
            continue  # exited mid-scan
        except OSError as exc:
            if isinstance(exc, PermissionError) and _exited_holding_nothing(pdir, seams.sleep):
                notes.append(f"pid {p} ({shown[:120]}) exited during the scan (zombie/dead); it holds no fds")
                continue
            if exe in FD_UNREADABLE_ALLOW:
                notes.append(f"pid {p} ({exe}) is allowlisted; its fds were not read")
                continue
            if let_be(pdir, shown, exc):
                continue
            return (f"cannot read the fds of pid {p} ({shown[:120]}): {exc}; its GPU use cannot be checked",
                    "process scan: unreadable fds", notes)
        for fd in fds:
            try:
                st = seams.fd_stat(fd)
            except (FileNotFoundError, ProcessLookupError):
                continue  # fd closed mid-scan
            except OSError as exc:
                if isinstance(exc, PermissionError) and _exited_holding_nothing(pdir, seams.sleep):
                    notes.append(f"pid {p} ({shown[:120]}) exited during the scan (zombie/dead); it holds no fds")
                    break
                if exe in FD_UNREADABLE_ALLOW:
                    notes.append(f"pid {p} ({exe}) is allowlisted; its fds were not read")
                    break
                if let_be(pdir, shown, exc):
                    break
                return (f"cannot read fd {fd.name} of pid {p} ({shown[:120]}): {exc}; its GPU use cannot be checked",
                        "process scan: unreadable fds", notes)
            if stat.S_ISCHR(st.st_mode) and st.st_rdev in rdevs:
                if queries is not None and card_query(pdir, argv, seams.fd_stat):
                    queries.append(f"pid {p}: {one_line(shown)}")
                    break
                ok, own = shares(pdir, argv, f"holds the GPU device via fd {fd.name}")
                if ok:
                    break
                return (f"a process holds the GPU device: pid {p} via fd {fd.name}: {shown}{own}",
                        f"process scan: pid {p} holds the GPU device", notes)
    if foreign:
        return None, f"process scan: {checked} same-uid processes, {len(foreign)} foreign beside this launch", notes
    return None, f"process scan: {checked} same-uid processes, no GPU job", notes


# ---------------------------------------------------------------- decision


def _allow_reason(allow_reason: str | None, env: Mapping[str, str]) -> str | None:
    if allow_reason is not None:
        if not allow_reason.strip():
            raise GateUsageError(f"{FLAG} needs a non-empty REASON")
        return allow_reason.strip()
    if ENV_ALLOW in env:
        if not env[ENV_ALLOW].strip():
            raise GateUsageError(f"{ENV_ALLOW} is set but empty; it needs a non-empty REASON")
        return env[ENV_ALLOW].strip()
    return None


def check(
    tool: str,
    *,
    allow_reason: str | None = None,
    device: str | None = None,
    shared_need_mib: int | None = None,
    env: Mapping[str, str] | None = None,
    for_pid: int | None = None,
    seams: Seams | None = None,
) -> GateDecision:
    """Decide; never prints or exits. Raises GateUsageError for an empty override reason. ``shared_need_mib``: this launch may
    share the card with foreign jobs, and needs so much free GPU memory (module text); None: it may not."""
    env = os.environ if env is None else env
    seams = seams or Seams()
    reason = _allow_reason(allow_reason, env)
    if not tool or not tool.strip():
        raise GateUsageError("tool name is empty")
    test_mode = env.get(ENV_TEST) == "1"
    # Only an exact "cpu" device skips; anything else ("0", "gpu", "mps", "cuda:1", "auto") is probed.
    if device is not None and str(device) == "cpu" and not test_mode:
        return GateDecision(EXIT_OK, "OK cpu-only", notes=[f"device {device}"])
    if env.get("CUDA_VISIBLE_DEVICES", None) == "" and not test_mode:
        return GateDecision(EXIT_OK, "OK cpu-only", notes=["CUDA_VISIBLE_DEVICES is empty"])
    device_file = next(iter(_gpu_devices(seams.dev_root)), None)
    self_pid = seams.pid if seams.pid is not None else os.getpid()
    marker_pid = for_pid if for_pid is not None else self_pid
    marker = f"{marker_pid}:{tool}"
    notes: list[str] = []
    passed = env.get(ENV_PASSED)
    if passed:
        head = passed.split(":", 1)[0]
        try:
            table = process_table(seams.proc_root)
            lineage = ancestors(self_pid, table)
        except OSError:
            lineage = set()
        # A strict ancestor other than init: pid 1 is every process's ancestor and the process's own pid
        # proves nothing, so neither may stand in for a gate that ran in a parent.
        beside = "; it passed beside foreign GPU processes (OK shared)" if passed.endswith(":" + MARKER_SHARED) else ""
        if beside and shared_need_mib is None:
            notes.append(f"{ENV_PASSED}={passed!r} is of a shared pass, and this launch does not ask to share: ignored")
        elif head.isdigit() and int(head) > 1 and int(head) != self_pid and int(head) in lineage:
            inherited = [f"{ENV_PASSED}={passed} names an ancestor{beside}"]
            if passed.endswith(":" + MARKER_ALLOWED):
                inherited.append(f"overridden: inherited from the parent gate ({ENV_PASSED}={passed}); "
                                 f"the parent passed with {FLAG}")
            return GateDecision(EXIT_OK, "OK inherited", notes=inherited, marker=passed, device=device_file)
        else:
            notes.append(f"{ENV_PASSED}={passed!r} does not name a strict non-init ancestor of pid {self_pid}: ignored")
    if for_pid is not None:
        try:
            lineage = ancestors(self_pid, process_table(seams.proc_root))
        except OSError:
            lineage = set()
        if for_pid <= 1 or for_pid == self_pid or for_pid not in lineage:
            raise GateUsageError(f"--for-pid {for_pid} is not a strict non-init ancestor of the gate (pid {self_pid})")
    smi = seams.nvidia_smi or _run_smi
    smi_present = seams.nvidia_smi is not None or shutil.which("nvidia-smi") is not None
    rdevs = seams.gpu_rdevs() if seams.gpu_rdevs is not None else gpu_device_rdevs(seams.dev_root)
    if not smi_present and not rdevs:
        # No GPU device node AND no nvidia-smi: this host has no GPU, so no GPU job can be beside us
        # (CI, CPU-only hosts). Either one present without the other refuses below (fail closed).
        return GateDecision(EXIT_OK, "OK no-gpu", notes=[*notes, "no /dev/dxg or /dev/nvidia* device and no nvidia-smi"])
    home = seams.home if seams.home is not None else Path.home()
    uid = seams.uid if seams.uid is not None else os.getuid()
    sharing: Sharing | None = None
    if shared_need_mib is not None:
        sharing, damage = sharing_policy(home, shared_need_mib, seams.today())
        if damage:
            notes.append(damage)
    # The processes first (module text). Not with the override, whose line says all that the gate saw, nor without a device to look for.
    if rdevs and reason is None and not test_mode and probe_processes(seams, self_pid, uid, sharing, home)[0]:
        # A process on its way out was gone when the utilisation had been sampled, and refused nobody. It gets the same time here.
        seams.sleep(UTIL_SAMPLES - 1.0)
        why, _, scan_notes = probe_processes(seams, self_pid, uid, sharing, home)
        if why:
            return GateDecision(EXIT_REFUSED, "REFUSED", reasons=[why], notes=[*notes, *scan_notes])
    reasons, seen = [], []
    memory, utilisation = probe_memory(smi, home), probe_utilisation(smi, seams.sleep)
    for r, s in (memory, utilisation):
        seen.append(s)
        if r:
            reasons.append(r)
    foreign: list[str] = []
    r, s, scan_notes = probe_processes(seams, self_pid, uid, sharing, home, foreign)
    seen.append(s)
    notes += scan_notes
    if r:
        reasons.append(r)
    readings = {"memory_used_mib": _seen_int(r"memory\.used ([0-9/]+) MiB", memory[1]),
                "utilisation_pct": _seen_int(r"utilisation (?:max )?([0-9]+) %", utilisation[1]), "foreign": foreign}

    def look_again() -> str | None:
        return probe_processes(seams, self_pid, uid, sharing, home)[0]

    if not reasons and not foreign:
        return GateDecision(EXIT_OK, "OK", notes=[*notes, "; ".join(seen)], marker=marker, device=device_file, look_again=look_again,
                            readings=readings)
    if sharing is not None and not r:
        why, free = probe_free(smi, sharing)
        if why is None and None in (readings["memory_used_mib"], readings["utilisation_pct"]):
            why = "sharing needs a reading of the memory in use and of the utilisation"
        if why is None and not foreign and memory[0]:
            why = "no process on this host accounts for the memory in use, so nobody can be named to share with"
        if why is None:
            seen.append(f"free {free} MiB, needs {sharing.need_mib} MiB")
            card_idle = not (memory[0] or utilisation[0])
            seen.append("the card is idle now" if card_idle else "the card is in use now; by whom cannot be told")
            return GateDecision(EXIT_OK, "OK shared", notes=[
                *notes, f"sharing is allowed by {SHARING_FILE} of {sharing.dated}", *(f"shared with: {x}" for x in foreign),
                "; ".join(seen)], marker=f"{marker}:{MARKER_SHARED}", device=device_file, look_again=look_again,
                readings={**readings, "memory_free_mib": free, "need_mib": sharing.need_mib, "card_idle": card_idle})
        reasons += [*(f"a foreign process: {x}" for x in foreign), why]
    if reason is not None:
        notes.append(f"overridden: reason={reason!r}; saw: {'; '.join(reasons)}")
        return GateDecision(EXIT_OK, "OK allowed", reasons=reasons, notes=notes, marker=f"{marker}:{MARKER_ALLOWED}", device=device_file)
    return GateDecision(EXIT_REFUSED, "REFUSED", reasons=reasons, notes=notes)


def still_alone(seams: Seams | None = None, own_mib: int = 0, asks: bool = True, queries: list[str] | None = None) -> tuple[str | None, int | None]:
    """For a launch that passed with ``OK``, holds the device and starts its children one after the other, before each further one:
    (why the card is no longer its own, or None; the memory in use in MiB).

    The memory clause and the process clause once more, the second without the owner's leave to share: a foreign job that has come
    since is a reason too. The utilisation, whose samples take four seconds, is not read. The memory of a child that has just ended
    may take a moment to come back, so a reading above the ceiling is taken again, a second later, up to ``SETTLE_READINGS`` times.
    ``own_mib``: the most that a child which already runs holds on the card (one that loads ahead of its turn).
    ``asks`` False: the process clause alone, which reads /proc, for a caller whose own children compute on the card. An
    answer about the memory may come only when they have ended (WSL, 2026-12-26: after up to 203 s).
    For the same reason a query of somebody else's may hold the device all that time, and one that was killed may take as long to end. Neither is
    a reason; ``queries``, the caller's list, names them. A process that lives and whose fds cannot be read for ``LOOK_AGAIN_S`` seconds is one."""
    seams = seams or Seams()
    home, left = seams.home if seams.home is not None else Path.home(), SETTLE_READINGS
    why, seen = probe_memory(seams.nvidia_smi or _run_smi, home, own_mib) if asks else (None, "")
    while why is not None and (left := left - 1) > 0:
        seams.sleep(1.0)
        why, seen = probe_memory(seams.nvidia_smi or _run_smi, home, own_mib)
    if why is None:
        why = probe_processes(seams, seams.pid if seams.pid is not None else os.getpid(), seams.uid if seams.uid is not None else os.getuid(),
                              queries=[] if queries is None else queries)[0]
    return None if why is None else one_line(why), _seen_int(r"memory\.used ([0-9/]+) MiB", seen)


def card_memory_mib() -> tuple[int, int]:
    """(the memory in use on the card, whoever holds it; all of its memory). Of several cards the most and the least."""
    used, total = (_int_lines(_run_smi([f"--query-gpu={what}", "--format=csv,noheader,nounits"]), what) for what in ("memory.used", "memory.total"))
    return max(used), min(total)


def _seen_int(pattern: str, seen: str) -> int | None:
    """The largest number in what a probe saw (one per card); None when it could not read."""
    m = re.search(pattern, seen)
    return max(int(x) for x in m[1].split("/")) if m else None


def _test_report(env: Mapping[str, str]) -> None:
    if env.get(ENV_TEST) == "1":
        print(f"gpu_gate-test: torch_imported={'torch' in sys.modules}", file=sys.stderr, flush=True)


def _emit(tool: str, decision: GateDecision) -> None:
    for note in decision.notes:
        if note.startswith("overridden:"):
            print(f"gpu_gate: !!! {tool}: BUSY-GPU OVERRIDE ({FLAG} / {ENV_ALLOW}) {note}", file=sys.stderr, flush=True)
        else:
            print(f"gpu_gate: {tool}: note: {note}", file=sys.stderr, flush=True)
    if decision.passed:
        print(f"gpu_gate: {tool}: {decision.status}", file=sys.stderr, flush=True)
    else:
        for r in decision.reasons:
            print(f"gpu_gate: {tool}: REFUSED: {r}", file=sys.stderr, flush=True)
        print(f"gpu_gate: {tool}: refused to start GPU work beside a running GPU job. If that is deliberate, "
              f"rerun with {FLAG} \"<reason>\" (agents may not).", file=sys.stderr, flush=True)


def require_gpu_idle(tool: str, *, allow_reason: str | None = None, device: str | None = None,
                     shared_need_mib: int | None = None) -> GateDecision:
    """Gate the current process: exit 8 on refusal, exit 2 on a usage error; on a pass to the card hold the device and export the marker.
    ``shared_need_mib``: as :func:`check`'s; tests/test_gpu_gate_coverage.py lists the launchers that give it."""
    try:
        decision = check(tool, allow_reason=allow_reason, device=device, shared_need_mib=shared_need_mib)
    except GateUsageError as exc:
        print(f"gpu_gate: {tool}: usage: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(EXIT_USAGE) from None
    if decision.device is not None and os.environ.get(ENV_TEST) != "1":
        why = None
        try:
            hold_gpu_device(decision.device)
        except OSError as exc:
            why = f"cannot hold the GPU device open, so the next launch would not see this one: {exc}"
        else:
            if decision.look_again is not None and (seen := decision.look_again()):
                _let_go()
                why = (f"another launch began at the same moment: {one_line(seen)}. It may have been refused for the same reason: "
                       "if none of them runs, start one of them again")
        if why is not None:
            decision = GateDecision(EXIT_REFUSED, "REFUSED", notes=decision.notes, reasons=[why])
    _emit(tool, decision)
    _test_report(os.environ)
    if not decision.passed:
        raise SystemExit(EXIT_REFUSED)
    if decision.marker:
        os.environ[ENV_PASSED] = decision.marker
    if os.environ.get(ENV_TEST) == "1":
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(EXIT_TEST_PASSED)
    return decision


def add_allow_busy_gpu_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        FLAG, dest="allow_busy_gpu", metavar="REASON", default=None,
        help="Start even though another GPU job appears to be running (non-empty reason required; "
             "printed loudly). Not for agents. See docs/operations.md 'GPU launch gate'.",
    )


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="gpu_gate", description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--tool", required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--for-pid", type=int, default=None,
                   help="the caller's pid (a shell passes $$); it must be an ancestor; the marker names it")
    add_allow_busy_gpu_argument(p)
    a = p.parse_args(argv)
    try:
        decision = check(a.tool, allow_reason=a.allow_busy_gpu, device=a.device, for_pid=a.for_pid)
    except GateUsageError as exc:
        print(f"gpu_gate: {a.tool}: usage: {exc}", file=sys.stderr, flush=True)
        return EXIT_USAGE
    _emit(a.tool, decision)
    if not decision.passed:
        return EXIT_REFUSED
    if decision.marker:
        print(f"{ENV_PASSED}={decision.marker}", flush=True)
    if os.environ.get(ENV_TEST) == "1":
        return EXIT_TEST_PASSED
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
