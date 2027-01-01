"""Phase stamps in a generation job's log, and the parser that turns a log into a phase table.

A stamp is ONE line on standard error, in exactly this form::

    [simple_rl] stamp <phase> generation=<g> mono_ns=<int> wall_ns=<int> pid=<int>[ proc=<p>/<K>]

- ``phase`` is one of :data:`PHASES`;
- ``mono_ns`` is ``time.monotonic_ns()`` (CLOCK_MONOTONIC: system-wide, so stamps of different processes, and the
  supervisors' job ``begin`` / ``end``, which use the same clock, are comparable);
- ``wall_ns`` is ``time.time_ns()`` (comparable with file times and the job records' ``wall`` / ``done``);
- ``pid`` is the writing process; ``proc``, on the collect processes' own stamps only, the process's index and how many
  processes the collect has.

Standard error, not output: the supervised job sends both to its log under ``jobs/`` (whose digest its record takes
after the job has ended), while a command's standard output stays what it was (the job's result line, a stage's JSON).
No sealed file holds a stamp, and nothing in the loop reads one back: the table is for people
(``python -m chess_anti_engine.simple_rl.phase_stamps <log>...``).

The table is a partition of the job: consecutive intervals from the record's ``begin`` to its ``end``, so the rows add
up to the job's total and the printed remainder is 0. The parser refuses (:class:`StampError`)
rather than print a table that a repeated, missing, misplaced or out-of-order stamp would make wrong.

Players may begin before their job's turn (scripts/run_block.py, ``older_net``). The log says so. Their stamps then do not divide the job, whose rows go
from ``collect_started`` to ``collect_played``, and stand only in the list of the processes, before ``collect_started`` with a minus sign.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

PREFIX = "[simple_rl] stamp "
QUOTED = "ahead: "  # begins a line that a log only quotes: of a job that was started ahead and did not make the generation (scripts/rl_run_block.py)
_EARLY = re.compile(r'^RUN_AHEAD \{.*"played_seconds": ', re.MULTILINE)  # the players had begun before the job's turn (scripts/rl_run_phase.py)
# In the order a generation passes them. The two of COLLECT_PHASES come once per collect process.
PHASES = (
    "gate_passed",            # the supervised job's fresh GPU gate admitted it (scripts/rl_vn_phase.py)
    "validation_passed",      # the job before has passed the supervisor's validation (waited for only when overlapped)
    "collect_started",        # the driver starts the collect processes: the collect's wall_seconds begins
    "collect_net_ready",      # a collect process: net loaded, evaluator built
    "collect_first_move",     # a collect process: its first network turn has played its moves
    "collect_played",         # every collect process has ended or is idle, or with collect.Leaving has written its last record: the collect's wall_seconds ends
    "collect_sealed",         # the collect's manifest is durable
    "trainer_build_started",  # train_generation: the window is loaded; the trainer's construction begins
    "trainer_built",          # train_generation: the trainer (model, optimizer, CUDA context) is constructed
    "updates_started",        # the phase's wall_seconds begins
    "first_update",           # the phase's first optimizer step has finished (on CUDA: after a synchronize)
    "last_update",            # the phase's last update has returned: its wall_seconds ends
    "post_train_readings",    # metrics.json is written (held-out, probes, histograms done)
    "receipt_written",        # the supervised job's phase.json is synced
)
COLLECT_PHASES = frozenset({"collect_net_ready", "collect_first_move"})
JOB_PHASES = frozenset({"gate_passed", "validation_passed", "receipt_written"})  # the supervised job's own; an unsupervised `run` has none
# What each interval of the table holds, by the stamp that ends it.
HOLDS = {
    "gate_passed": "interpreter, start checks, GPU gate",
    "validation_passed": "wait for the validation of the job before (0 unless overlapped)",
    "collect_started": "torch import, settings proofs, opening draw, plan",
    "collect_net_ready": "process start, net and evaluator (the process that moves first)",
    "collect_first_move": "engines, tablebases, first network turn (the same process)",
    "collect_played": "play, drain, last shard, process exits (not with seal_beside_ends)",
    "collect_sealed": "merge, row statistics, manifest",
    "trainer_build_started": "collect check, window load, targets, what is left of the card's rest",
    "trainer_built": "trainer construction, its imports and CUDA context",
    "updates_started": "optimizer restore, probes, average, resume key",
    "first_update": "first update",
    "last_update": "the other updates and the snapshot",
    "post_train_readings": "checkpoint, held-out, probes, histograms",
    "receipt_written": "train manifest, train check, receipt",
}
_LINE = re.compile(r"\[simple_rl\] stamp (?P<phase>[a-z_]+) generation=(?P<generation>-?\d+) "
                   r"mono_ns=(?P<mono_ns>\d+) wall_ns=(?P<wall_ns>\d+) pid=(?P<pid>\d+)"
                   r"(?: proc=(?P<proc>\d+)/(?P<procs>\d+))?")
_ADMITTED = re.compile(r"^[A-Z]+_ADMITTED$", re.MULTILINE)  # a supervised child's own line after its gate


class StampError(ValueError):
    """The log's stamps do not give a table that can be trusted."""


@dataclass(frozen=True)
class Stamp:
    phase: str
    generation: int
    mono_ns: int
    wall_ns: int
    pid: int
    proc: int | None = None
    procs: int | None = None


def format_stamp(stamp: Stamp) -> str:
    """The exact line (without its newline) :func:`parse_line` reads back."""
    if stamp.phase not in PHASES:
        raise ValueError(f"unknown phase {stamp.phase!r}")
    if stamp.phase not in COLLECT_PHASES:
        if stamp.proc is not None or stamp.procs is not None:
            raise ValueError(f"{stamp.phase}: proc belongs to the collect processes' stamps only")
        tail = ""
    elif stamp.proc is None or stamp.procs is None or not 0 <= stamp.proc < stamp.procs:
        raise ValueError(f"{stamp.phase}: needs its process index and count, got {stamp.proc}/{stamp.procs}")
    else:
        tail = f" proc={stamp.proc}/{stamp.procs}"
    return (f"{PREFIX}{stamp.phase} generation={stamp.generation} mono_ns={stamp.mono_ns} "
            f"wall_ns={stamp.wall_ns} pid={stamp.pid}{tail}")


def stamp(phase: str, *, generation: int, proc: int | None = None, procs: int | None = None) -> None:
    """Write one stamp line to standard error, now. A write that fails is dropped: a log line must never fail the
    phase it times, and the parser names the stamp that is missing."""
    line = format_stamp(Stamp(phase, int(generation), time.monotonic_ns(), time.time_ns(), os.getpid(),
                              None if proc is None else int(proc), None if procs is None else int(procs)))
    try:
        sys.stderr.write(line + "\n")
        sys.stderr.flush()
    except (OSError, ValueError, AttributeError):  # a full disk or a broken pipe; a closed stream; no stream at all
        pass


def parse_line(line: str) -> Stamp | None:
    """The stamp on this line, or None when it carries none. A stamp that does not start its line, or does not have
    the exact form, raises."""
    if PREFIX not in line or line.startswith(QUOTED):
        return None
    if not line.startswith(PREFIX):
        raise StampError(f"a stamp does not start its line: {line!r}")
    m = _LINE.fullmatch(line)
    if m is None:
        raise StampError(f"malformed phase stamp: {line!r}")
    s = Stamp(m["phase"], int(m["generation"]), int(m["mono_ns"]), int(m["wall_ns"]), int(m["pid"]),
              None if m["proc"] is None else int(m["proc"]), None if m["procs"] is None else int(m["procs"]))
    try:
        format_stamp(s)
    except ValueError as exc:
        raise StampError(f"malformed phase stamp: {line!r}: {exc}") from exc
    return s


def parse_stamps(text: str) -> list[Stamp]:
    """Every stamp in a log, in file order."""
    return [s for s in map(parse_line, text.splitlines()) if s is not None]


@dataclass(frozen=True)
class Table:
    """One generation. ``rows``: (from, to, ns), consecutive, from the job's begin to its end (without a job record:
    from the first stamp to the last). ``procs``: per collect process, ns from ``collect_started`` to its two stamps."""

    generation: int
    job: str | None
    rows: tuple[tuple[str, str, int], ...]
    total_ns: int
    collect_ns: int
    updates_ns: int
    procs: tuple[tuple[int, int], ...]

    @property
    def remainder_ns(self) -> int:
        """The part of the total that no row holds: 0, the rows being consecutive. Printed as the check of that."""
        return self.total_ns - sum(ns for _, _, ns in self.rows)

    @property
    def outside_ns(self) -> int:
        return self.total_ns - self.collect_ns - self.updates_ns


def _generation(g: int, stamps: Sequence[Stamp], supervised: bool, job: Mapping[str, Any] | None, early: bool = False) -> Table:
    single: dict[str, Stamp] = {}
    by_proc: dict[str, dict[int, Stamp]] = {p: {} for p in COLLECT_PHASES}
    for s in stamps:
        group: dict[Any, Stamp] = single if s.proc is None else by_proc[s.phase]
        key = s.phase if s.proc is None else s.proc
        if key in group:
            who = "" if s.proc is None else f" by process {s.proc}"
            raise StampError(f"generation {g}: {s.phase} is stamped twice{who}: the log holds more than one attempt")
        group[key] = s
    expected = [p for p in PHASES if p not in COLLECT_PHASES and (supervised or p not in JOB_PHASES)]
    counts = {s.procs for s in stamps if s.procs is not None}
    if len(counts) > 1:
        raise StampError(f"generation {g}: the collect processes disagree on their number: {sorted(map(str, counts))}")
    k = counts.pop() if counts else None
    missing = [p for p in expected if p not in single]
    missing += [f"{phase} of process {p}" for phase in PHASES if phase in COLLECT_PHASES
                for p in range(k or 0) if p not in by_proc[phase]]
    if not k:
        missing += sorted(COLLECT_PHASES)
    if missing:
        raise StampError(f"generation {g}: no stamp for {', '.join(missing)}: the log is cut, or the job did not run "
                         "the whole generation")
    if len(pids := {s.pid for s in single.values()}) > 1:
        raise StampError(f"generation {g}: the driver's stamps come from {len(pids)} processes: more than one attempt")
    ready, moved = by_proc["collect_net_ready"], by_proc["collect_first_move"]
    procs = sorted(moved)
    if any(ready[p].pid != moved[p].pid for p in procs):
        raise StampError(f"generation {g}: a collect process's two stamps come from two processes")
    # Every process between the collect's start and end; the one that moves first splits the interval between them.
    for p in procs:
        _ordered(g, [*([] if early else [single["collect_started"]]), ready[p], moved[p], single["collect_played"]])
    lead = min(procs, key=lambda p: moved[p].mono_ns)
    chain = [ready[lead] if p == "collect_net_ready" else moved[lead] if p == "collect_first_move" else single[p]
             for p in PHASES if p in expected or (p in COLLECT_PHASES and not early)]
    _ordered(g, chain)
    points = [(s.phase, s.mono_ns) for s in chain]
    if job is not None:
        points = [("job begin", job["begin"]), *points, ("job end", job["end"])]
        if points[0][1] > points[1][1] or points[-2][1] > points[-1][1]:
            raise StampError(f"generation {g}: stamps outside the job record's begin and end: not this log's record")
    start = single["collect_started"].mono_ns
    return Table(
        generation=g, job=None if job is None else str(job["label"]),
        rows=tuple((a, b, t1 - t0) for (a, t0), (b, t1) in pairwise(points)),
        total_ns=points[-1][1] - points[0][1] if job is None else job["end"] - job["begin"],
        collect_ns=single["collect_played"].mono_ns - start,
        updates_ns=single["last_update"].mono_ns - single["updates_started"].mono_ns,
        procs=tuple((ready[p].mono_ns - start, moved[p].mono_ns - start) for p in procs))


def _ordered(g: int, chain: Sequence[Stamp]) -> None:
    for a, b in pairwise(chain):
        if b.mono_ns < a.mono_ns:
            raise StampError(f"generation {g}: {b.phase} is stamped before {a.phase}: more than one attempt, or a "
                             "restarted clock")


def _job(record: Mapping[str, Any], log: bytes) -> dict[str, Any]:
    """The label and clock of a supervisor's job record, which must be this log's (it holds the log's digest)."""
    if record.get("log") != hashlib.sha256(log).hexdigest():
        raise StampError("the job record holds another digest for this log: the log changed, or is another job's")
    begin, end = record.get("begin"), record.get("end")
    if type(begin) is not int or type(end) is not int:
        raise StampError("the job record has no begin and end on the monotonic clock (a recovered job): no total")
    return {"label": record["request"]["label"], "begin": begin, "end": end}


def phase_tables(log: bytes, record: Mapping[str, Any] | None = None) -> list[Table]:
    """One table per generation of the log. ``record``: the supervisor's job record, whose one generation the log is.
    Raises :class:`StampError` instead of returning a wrong or partial table."""
    text = log.decode(errors="replace")
    if PREFIX in text.rpartition("\n")[2]:
        raise StampError("the log ends inside a stamp")
    stamps = parse_stamps(text)
    if not stamps:
        raise StampError("no phase stamps in this log (written by code without them, or cut before the first)")
    by_generation: dict[int, list[Stamp]] = {}
    for s in stamps:
        by_generation.setdefault(s.generation, []).append(s)
    job = None if record is None else _job(record, log)
    if job is not None and [f"{g}" for g in by_generation] != [job["label"].rpartition("-")[2]]:
        raise StampError(f"job {job['label']}: its log has stamps of generation(s) {sorted(by_generation)}")
    supervised = job is not None or _ADMITTED.search(text) is not None or any(s.phase in JOB_PHASES for s in stamps)
    return [_generation(g, by_generation[g], supervised, job, _EARLY.search(text) is not None) for g in sorted(by_generation)]


def format_table(t: Table) -> str:
    def line(name: str, ns: int, note: str = "") -> str:
        return f"{name:<46} {ns / 1e9:>9.3f}  {note}".rstrip()

    out = [f"generation {t.generation}, {'no job record' if t.job is None else f'job {t.job}'}, "
           f"{len(t.procs)} collect process(es)", f"{'interval':<46} {'seconds':>9}  holds"]
    out += [line(f"{a} -> {b}", ns, "result line, exit, reap" if b == "job end" else HOLDS[b]) for a, b, ns in t.rows]
    out += [line("total", t.total_ns, "job begin to job end" if t.job is not None else
                 "first stamp to last stamp; what the job did before and after them is NOT in it"),
            line("remainder", t.remainder_ns, "total minus the rows above"),
            line("collect", t.collect_ns, "collect_started -> collect_played (stats.json wall_seconds)" if min(b for _, b in t.procs) >= 0 else
                 "collect_started -> collect_played; its players had begun before that (stats.json played_ahead)"),
            line("updates", t.updates_ns, "updates_started -> last_update (metrics.json wall_seconds)"),
            line("outside collect and updates", t.outside_ns, "total minus these two"),
            f"{'collect process':<16} {'net ready':>10} {'first move':>11} {'between':>9}  "
            "seconds after collect_started"]
    out += [f"{p:<16} {a / 1e9:>10.3f} {b / 1e9:>11.3f} {(b - a) / 1e9:>9.3f}" for p, (a, b) in enumerate(t.procs)]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print the phase table of each generation in the given job logs. A "
                                     "supervisor's job record (<log name>.json beside the log) gives the job's begin "
                                     "and end. Exits 1 if any log gives no trustworthy table.")
    parser.add_argument("logs", nargs="+", type=Path)
    a = parser.parse_args(argv)
    failed = False
    for path in a.logs:
        print(f"# {path}")
        record = path.with_suffix(".json")
        try:
            tables = phase_tables(path.read_bytes(), json.loads(record.read_text()) if record.is_file() else None)
        except StampError as exc:
            print(f"no table: {exc}")
            failed = True
            continue
        print("\n\n".join(map(format_table, tables)))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
