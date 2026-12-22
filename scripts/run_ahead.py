"""The audits of a resume, worked out ahead of the walk by several processes.

A resume proves every sealed generation again before it starts a GPU job, while the card is idle. One after another, 62 generations of run VP
took 21 minutes. An audit only reads the sealed files and returns a row, so the rows can be worked out side by side. The walk then
takes each row at the place where it would have computed it, in its own order, and judges it itself. What it proves does not change:

  - The same functions run on the same files. What one raises for a generation is raised at that generation's place in the walk.
  - A process that dies refuses the resume (a pause, exit 75). Its generation is never skipped.
  - ``close`` waits until every process has ended and looks that none is left. The supervisor calls it before its first GPU job.
  - The processes hold no GPU: each one reports the devices it has open with every answer, and any at all is refused.

``RUN_AUDIT_PROCESSES`` sets how many there are, 1 to 8 and 8 by default. With 1 the walk computes every row itself, as before.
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
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

from scripts.tied_prepare import check
from scripts.vm_control import Interrupted

SETTING, MOST = "RUN_AUDIT_PROCESSES", 8
DEVICES = ("/dev/dxg", "/dev/nvidia")


def processes() -> int:
    said = os.environ.get(SETTING, str(MOST))
    check(said.isdecimal() and 1 <= int(said) <= MOST, f"{SETTING} is {said!r}, and must be 1 to {MOST}")
    return int(said)


# ── In the processes ───────────────────────────────────────────────────────


def _begin(parent: int) -> None:
    """End with the supervisor, however it ends; and no GPU."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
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


@contextlib.contextmanager
def _alive(label: str) -> Generator[None]:
    try:
        yield
    except BrokenProcessPool as exc:
        raise Interrupted(f"{label}: a process of the parallel audit died, so the sealed generations are not proved; the next resume audits "
                          f"them again ({SETTING}=1 does it without other processes)") from exc


class Ahead:
    """``work``: (function, line, generation) of everything the walk will ask for."""

    def __init__(self, run: Path, work: list[tuple[Callable, str, int]], count: int) -> None:
        self.began = time.monotonic()
        self.pool = ProcessPoolExecutor(count, mp_context=multiprocessing.get_context("spawn"), initializer=_begin, initargs=(os.getpid(),))
        before = {p.pid for p in multiprocessing.active_children()}
        self.asked: dict[tuple[Callable, str, int], Future] = {}
        for f, line, g in work:
            with _alive(f"{line}-{g}"):
                self.asked[f, line, g] = self.pool.submit(_answer, f, run, line, g)
        # The pool starts a process while it takes work, and none after the last piece.
        self.pids = sorted(p.pid for p in multiprocessing.active_children() if p.pid is not None and p.pid not in before)

    def __contains__(self, key: object) -> bool:
        return key in self.asked

    def take(self, f: Callable, line: str, g: int) -> Any:
        """What the function returned for this generation; raises what it raised there."""
        with _alive(f"{line}-{g}"):
            done, what, devices = self.asked[f, line, g].result()
        if devices:
            raise Interrupted(f"{line}-{g}: a process of the parallel audit holds {devices}")
        if not done:
            raise what
        return what

    def took(self) -> float:
        return time.monotonic() - self.began

    def close(self) -> None:
        """Every process has ended, and is seen to have ended. Work that nobody will ask for any more is dropped."""
        self.pool.shutdown(wait=True, cancel_futures=True)
        left = [p for p in self.pids if Path(f"/proc/{p}").exists()]
        if left:
            raise Interrupted(f"processes {left} of the parallel audit are still there: no job starts beside them")
