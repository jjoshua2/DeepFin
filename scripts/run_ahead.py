"""The audits of a resume, worked out ahead of the walk by several processes.

A resume proves every sealed generation again before it starts a GPU job, while the card is idle. One after another, 62 generations of run VP
took 21 minutes. An audit only reads the sealed files and returns a row, so the rows can be worked out side by side. The walk then
takes each row at the place where it would have computed it, in its own order, and judges it itself. What it proves does not change:

  - The same functions run on the same files. What one raises for a generation is raised at that generation's place in the walk.
  - A process that dies or cannot start, or half an hour without any answer, refuses the resume (a pause, exit 75). No generation is skipped.
  - A signal or a marker is seen while the walk waits, and pauses it. So a marker left in place also holds back the end
    record of a run whose jobs are all sealed; the serial walk looked only before a job. The pause says why.
  - ``close`` ends every process and looks that none is left. The supervisor calls it before its first GPU job. (Python's own resource
    tracker, which comes with the first process, stays until the supervisor ends. It runs none of this code and opens no file of the run.)
  - The processes hold no GPU: each one reports the devices it has open with every answer, and any at all is refused.

``RUN_AUDIT_PROCESSES`` sets how many there are, 1 to 8 and 8 by default. With 1 the walk computes every row itself, as before. Each process
computes with one thread.
"""

from __future__ import annotations

import contextlib
import ctypes
import multiprocessing
import os
import pickle
import signal
import time
from collections.abc import Callable, Generator
from concurrent.futures import Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

from scripts.tied_prepare import check
from scripts.vm_control import Interrupted

SETTING, MOST = "RUN_AUDIT_PROCESSES", 8
DEVICES = ("/dev/dxg", "/dev/nvidia")
SILENT_S = 1800  # without any answer. One audit whose files were not in memory took 102 s: eight that share the disk may need 14 min
LOOK_S, END_S = 1, 60


def processes() -> int:
    said = os.environ.get(SETTING, str(MOST))
    check(said.isdecimal() and 1 <= int(said) <= MOST, f"{SETTING} is {said!r}, and must be 1 to {MOST}")
    return int(said)


# ── In the processes ───────────────────────────────────────────────────────


def _begin(parent: int) -> None:
    """End with the supervisor, however it ends; no GPU; one thread (numpy and torch are not loaded yet)."""
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for sig in (signal.SIGHUP, signal.SIGINT):  # a terminal sends them to the supervisor too, which decides
        signal.signal(sig, signal.SIG_IGN)
    ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)  # PR_SET_PDEATHSIG
    if os.getppid() != parent:
        os._exit(1)


def held(fds: Path = Path("/proc/self/fd")) -> list[str]:
    """The GPU devices that this process has open."""
    found = set()
    for fd in fds.iterdir():
        try:
            target = os.readlink(fd)
        except OSError:
            continue  # the listing's own
        if target.startswith(DEVICES):
            found.add(target)
    return sorted(found)


def audit(run: Path, line: str, g: int) -> dict:
    from scripts import run_checks

    return run_checks.of_run(run).check_generation(run, line, g)


def values(run: Path, line: str, g: int) -> Any:
    from scripts import run_checks, vp_proofs

    loop = run / line / "loop"
    return vp_proofs.values(loop / f"gen_{g:04d}/train/model_avg.pt", loop / "probe.npz", run_checks.of_run(run).LIMITS)


def _answer(work: Callable, *at: Any) -> tuple[bool, Any, list[str]]:
    """(whether it returned, what it returned or raised, the GPU devices held)."""
    try:
        done, what = True, work(*at)
    except Exception as exc:
        done, what = False, exc
        try:
            pickle.loads(pickle.dumps(exc))
        except Exception:  # one that cannot travel keeps its text, and whether the walk takes it for a refusal
            what = ValueError(str(exc)) if isinstance(exc, ValueError) else RuntimeError(f"{type(exc).__name__}: {exc}")
    return done, what, held()


# ── In the supervisor ──────────────────────────────────────────────────────

AGAIN = f"the sealed generations are not proved, and the next resume audits them again ({SETTING}=1 does it without other processes)"


@contextlib.contextmanager
def _alive(label: str) -> Generator[None]:
    try:
        yield
    except BrokenProcessPool as exc:
        raise Interrupted(f"a process of the parallel audit died while the walk waited for {label}: {AGAIN}") from exc


class Ahead:
    """``work``: (function, line, generation) of everything the walk will ask for, in its order. ``stop``: why the supervisor must pause now,
    or None."""

    def __init__(self, run: Path, work: list[tuple[Callable, str, int]], count: int, stop: Callable[[], str | None] = lambda: None) -> None:
        self.began = self.heard = time.monotonic()
        self.stop = stop
        self.pool = ProcessPoolExecutor(count, mp_context=multiprocessing.get_context("spawn"), initializer=_begin, initargs=(os.getpid(),))
        self.asked: dict[tuple[Callable, str, int], Future] = {}
        others, ready = multiprocessing.active_children(), False
        try:
            for f, line, g in work:
                with _alive(f"{line}-{g}"):
                    self.asked[f, line, g] = self.pool.submit(_answer, f, run, line, g)
                self.asked[f, line, g].add_done_callback(self._answered)
            ready = True
        except (OSError, RuntimeError) as exc:
            raise Interrupted(f"a process of the parallel audit cannot be started ({exc}): {AGAIN}") from exc
        finally:
            # The pool starts a process while it takes work, and none after the last piece.
            self.workers = [p for p in multiprocessing.active_children() if p not in others]
            self.pids = sorted(p.pid for p in self.workers if p.pid is not None)
            if not ready:
                self.end()

    def _answered(self, _: Future) -> None:
        self.heard = time.monotonic()

    def __contains__(self, key: object) -> bool:
        return key in self.asked

    def take(self, f: Callable, line: str, g: int) -> Any:
        """What the function returned for this generation; raises what it raised there."""
        future = self.asked[f, line, g]
        while True:
            if reason := self.stop():
                raise Interrupted(f"{reason}, during the parallel audit")
            if wait([future], LOOK_S).done:
                break
            if time.monotonic() - self.heard > SILENT_S:
                still = dict.fromkeys(f"{x}-{k}" for (_, x, k), asked in self.asked.items() if asked.running())
                raise Interrupted(f"no answer from the parallel audit for {SILENT_S / 60:.0f} min, at work on {', '.join(still)}: {AGAIN}")
        with _alive(f"{line}-{g}"):
            done, what, devices = future.result()
        if devices:
            raise Interrupted(f"{line}-{g}: a process of the parallel audit holds {devices}")
        if not done:
            raise what
        return what

    def took(self) -> float:
        return time.monotonic() - self.began

    def end(self) -> list[int]:
        """End the processes, also one at work: they only read, and nobody will ask for more. Returns those still there after a minute."""
        self.pool.shutdown(wait=False, cancel_futures=True)
        for p in self.workers:
            p.kill()
        until = time.monotonic() + END_S
        while True:
            known = {p.pid for p in multiprocessing.active_children()}  # this also collects those that have ended, so that they leave /proc
            left = [p for p in self.pids if p in known or Path(f"/proc/{p}").exists()]
            if not left or time.monotonic() > until:
                return left
            time.sleep(0.02)

    def close(self) -> None:
        """Every process has ended, and is seen to have ended."""
        if left := self.end():
            raise Interrupted(f"processes {left} of the parallel audit are still there: no job starts beside them")
