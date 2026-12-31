"""CPU supervisor and deterministic recount of a run that is described by a table (scripts/runs/<name>.py).

VP's supervisor (scripts/vp_control.py) with its own command and child: the walk, the stops of an arm, the pauses, the value drift
readings, the recovery and the recount are VP's, VO's and VN's code. The name of the permit's run chooses the table, and the
start record binds the table's digest. What differs from VP follows from the table: the lines, the parent and which line of it
is continued, the limits, and whether the value drift stop applies to the control, where it ends the run.

The parent is a sealed run with its deciding panel's decision, named in the permit: VP, or an earlier run with a table. A table with
a ``chain`` describes one line that goes on over many runs, its links (scripts/run_chain.py).

What waits and what ends, beside VP's rules:

  - A job that the GPU gate refuses is tried again until the run's hours end, and the log says every ten minutes for how long and
    because of which process.
  - While ``<NAME>-HOLD`` lies beside the run's directory, no job starts and the run stays as it is: a job that plays goes on to
    its end. (``PAUSE`` in the run's directory ends the job at once, and the run needs a resume.)
  - A child that ended before its first move (no GPU, no memory) is a pause and no failure, NOT_PLAYED_TRIES times a job. The next
    one is the job's last. So is one that ended before the gate let it in and left nothing (a kill, a failed import). A child that
    fails after it has played is counted as in every run before.
  - In a run whose table has a ``block`` the generations are started by the conductor of one, which has passed the gate
    (scripts/run_block.py). A conductor that is lost counts as its child would. When the child had finished, its generation is sealed.
    With ``players_ahead`` in it the conductor may start a job before this supervisor asks for it, and that job waits. With ``older_net``
    too its players play meanwhile. A generation's folder may then be there before its job's turn; only the conductor or the job itself says
    whether it is gone on with, and what is not lies aside and stands in the end record (``thrown_away``).
  - A link whose permit names an earlier one's identity collect (``identity_played``: scripts/run_identity.py) makes none: its first job is
    a generation. The claim refuses that after a boot, or with another pin, driver, interpreter, C library, Stockfish, tablebase or set of
    packages.
  - The links of a line whose permits name the same folder (``programs``) share the compiled net's programs: the first of them makes them, and the others
    begin with players that stay at once. The folder is emptied and filled anew by the rule of compiled_forward.py alone, so it may lie in no run.
  - In such a run a player that writes nothing for two minutes is named in this log (``SILENT PLAYERS``), and again every ten. Nothing is stopped for that.

Commands (absolute paths, CPython 3.13 with CPU-only PyTorch):

    run     --permit P --sha256 S                       single use: claims the run and starts it
    resume  --permit P --sha256 S --start-sha256 T      after a host stop or a deliberate pause
    verify  --permit P --sha256 S --end-sha256 E        offline; prints continue_from and elapsed time per line. Start it with
                                                        CUDA_VISIBLE_DEVICES= (empty), or the GPU gate takes it for GPU work
    close   --permit P --sha256 S --start-sha256 T --close-permit C --close-sha256 D
                                                        a link that stopped for good (scripts/run_close.py), by a person only

A resume works out the audits of the sealed generations in several processes, which have ended before its first GPU job
(scripts/run_ahead.py; the environment's RUN_AUDIT_PROCESSES, 1 to 8).

Exit 0 is the end seal, exit 75 a resumable stop, exit 13 a terminal stop. Nothing is deleted.
"""

from __future__ import annotations

import collections
import contextlib
import fcntl
import functools
import os
import sys
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_anti_engine.simple_rl.phase_stamps import PREFIX, QUOTED
from scripts import run_ahead, run_block, run_chain, run_checks, run_close, run_identity, run_panel, run_reading, run_table, vm_control, vn_checks
from scripts import vn_control, vp_checks, vp_control, vp_panel
from scripts.run_checks import Checks
from scripts.tied_prepare import check, read, sha
from scripts.vlc_checks import EXIT_INVALID
from scripts.vm_control import NS, halt

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "scripts/run_control.py"
PHASE = ROOT / "scripts/rl_run_phase.py"
TOOL, TAG = "rl_run_phase", "RUN"
NOT_PLAYED = "no move played"  # the job record's word for a child that ended before its first move
NOT_PLAYED_TRIES = 3  # so many of them are pauses
CONDUCTOR = "conductor"  # and for a job in a block that had finished when the block's conductor was lost
PROGRAMS = "programs"  # of a permit: the folder of compiled programs that the links share
SAY_EVERY_NS = 600 * NS
LOOK_S = 5  # between two looks after the players
LIMITED = 3  # so many blocks in a row that ended at a memory limit are worth a line of their own


def recount_decision(run: Path, bank: Path, decision: Path, end_sha: str, kind: str, last: bool = False) -> dict:
    """The decision of the parent, a run of this kind, recounted by its own panel; of a link, the reading that was due at its end, or, as
    the ``last`` of a chain, the closing one."""
    if run_chain.named(kind)[1] is not None:
        return run_reading.recount(run, bank, decision, end_sha, last)
    panel = vp_panel if kind == vp_checks.RUN_PREFIX else run_panel.Panel(run_checks.of_parent(kind))
    return vp_checks.recount_decision(run, bank, decision, end_sha, panel)


def played(log_text: str) -> bool:
    """A process of the job's collect has played its first moves: each stamps it (simple_rl/collect.py). Not one of a job that was started ahead and lost, which
    the log only quotes."""
    return any(f"{PREFIX}collect_first_move " in x for x in log_text.splitlines() if not x.startswith(QUOTED))  # anywhere in a line: the processes share one log


class Run(vp_control.Run):
    """VP's walk over a table's lines, with this command and child. ``of`` binds the table."""

    CONTROL, PHASE, TOOL, TAG = CONTROL, PHASE, TOOL, TAG
    ahead: run_ahead.Ahead | None = None
    GATE_WAIT_S = None
    block: run_block.Block | None = None  # the open one, whose conductor may start the next generation
    playing: run_block.Job | None = None  # the last job that a conductor was asked for
    cut: str | None = None  # why the block before the next one ended early, where one job makes a block
    limited = 0  # how many blocks in a row ended at a memory limit

    def __init__(self, si: dict, live: bool) -> None:
        super().__init__(run_chain.counted(si, Path(si["run"])), live)
        self.resumable = (*self.resumable, NOT_PLAYED)
        self.out_of_tries: str | None = None  # the job whose child ended before its first move once too often
        if "block" in si:
            self.resumable = (*self.resumable, CONDUCTOR)
        self.said_ns = 0  # how long the present wait had lasted when the log last spoke of it
        self.closing = False  # run_close.close checks what it seals, with this walk
        self.began = 0.0  # when the job that runs was asked for, by the clock of the file times
        self.looked = 0.0
        self.silent: dict[tuple[str, int], int] = {}  # (job, player): for how many seconds it had written nothing when the log last spoke of it

    @staticmethod
    def of(checks: Checks) -> type[Run]:
        class Bound(Run):
            CHECKS = checks

            @staticmethod
            def planned(si: dict) -> list[dict]:
                plan = vp_control.plan_of(si, checks)  # of a closed link the part before its last generation
                return [j for j in plan if j["kind"] == "identity" or j["generation"] <= si["bases"][j["line"]] + si["n"][j["line"]]]

        return Bound

    @staticmethod
    def counted(si: dict, run: Path) -> dict:
        return run_chain.counted(si, run)

    # Waiting between two jobs
    def says(self, waited_ns: int, first: bool, text: str) -> None:
        """One line at the beginning of a wait, and one every ten minutes."""
        if first or waited_ns - self.said_ns >= SAY_EVERY_NS:
            self.said_ns = 0 if first else waited_ns
            print(f"waiting for {waited_ns // (60 * NS)} min: {text}", flush=True)

    def waits(self, label: str, refusals: int, ns: int, log: Path) -> None:
        why = [x for x in log.read_text(errors="replace").splitlines() if x.startswith("gpu_gate: ") and "REFUSED" in x]
        self.says(ns, refusals == 1, f"the GPU for {label}, refused {refusals} times. {why[-1][:300] if why else 'The gate gave no reason'}")

    @property
    def marker(self) -> Path:
        return self.run.parent / f"{self.CHECKS.t.name}-HOLD"

    def hold(self, label: str, reserve: int) -> None:
        self.end_ahead()  # a wait may last for days, and the rows before this job are all taken
        marker, begun = self.marker, time.monotonic_ns()
        first = True
        while os.path.lexists(marker):
            self.end_block(f"{marker.name} lies beside the run")  # its conductor holds the card
            reason = vn_control.stop_reason(self.si, self.att, reserve)
            if reason:
                halt(reason)
            self.says(time.monotonic_ns() - begun, first, f"{marker.name} lies beside the run; {label} starts when it is gone")
            first = False
            time.sleep(5)
        if not first:
            print(f"{marker.name} is gone: {label} starts", flush=True)

    def prepared(self) -> dict:
        if self.live and not os.path.lexists(self.run / "prepared.json"):
            self.hold("the copy of the lineage", vn_control.RESERVE_S["generation"])
        out = super().prepared()
        if self.live and PROGRAMS in self.si:
            shares_programs(self.run / self.CHECKS.CONTROL / "loop", Path(self.si[PROGRAMS]))
        return out

    # A child that ended before its first move
    def unplayed(self, label: str) -> int:
        return sum(j["interrupted"] == NOT_PLAYED and j["name"].rpartition("_a")[0] == label for j in self.trace)

    def classify(self, spec: dict, rec: dict, log_text: str) -> None:
        super().classify(spec, rec, log_text)
        if "block" in self.si and (at := run_block.place(log_text, self.TAG)) is not None:
            rec["block"] = at
        if rec["interrupted"] == "failed" and rec["complete"] and self.playing is not None and self.playing.code is None:
            rec["interrupted"] = CONDUCTOR  # the exit code is not the job's, which had finished: sealed from its output, as after a stop
        if rec["interrupted"] is None and rec["code"] not in (0, 8, EXIT_INVALID) and not self.admitted(log_text) and not self.occupied(self.dest(spec)):
            rec.update(interrupted="failed", output=os.path.lexists(self.dest(spec)), complete=False)  # it ended before the gate let it in, and left nothing
        if rec["interrupted"] != "failed" or rec["complete"] or played(log_text):
            return
        n = self.unplayed(spec["label"]) + 1
        if n > NOT_PLAYED_TRIES:
            self.out_of_tries = spec["label"]  # stays a failure, and the job's last
            return
        rec["interrupted"] = NOT_PLAYED
        print(f"{spec['label']} ended before its first move (exit {rec['code']}), {n} of at most {NOT_PLAYED_TRIES} times", flush=True)

    def spent(self, label: str) -> bool:
        return self.out_of_tries == label

    def accept(self, spec: dict, path: Path, rec: dict, reserve: int, refusals: dict[int, int]) -> bool:
        done = super().accept(spec, path, rec, reserve, refusals)
        if "block" in self.si:
            self.in_its_place(spec, rec, path.with_suffix(".log").read_text(), done)
        if rec["interrupted"] == NOT_PLAYED:
            text, rel = path.with_suffix(".log").read_text(), self.dest(spec).relative_to(self.run)
            later = self.attempts[rec["attempt"] + 1:]
            left = self.run / "aside" / f"{rec['attempt'] + 1:02d}" / rel if later else self.dest(spec)
            check((self.admitted(text) or rec["output"] is False or not self.occupied(left)) and not played(text) and rec["complete"] is False
                  and self.unplayed(spec["label"]) <= NOT_PLAYED_TRIES, "a child that ended before its first move")
            check(not later or rec["output"] is (str(rel) in later[0]["aside"]), "its output was not moved aside")
        return done

    def read_drift(self, line: str, g: int) -> dict:
        """A close also makes the reading that a lost supervisor had not written: nobody can resume the link for it any more."""
        live, self.live = self.live, self.live or self.closing
        try:
            return super().read_drift(line, g)
        finally:
            self.live = live

    # The chain
    def carried(self) -> list[dict]:
        chain = self.si["parent"].get("chain")
        return [] if chain is None else run_chain.carried(chain)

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
        if self.older and self.live:
            for label, seconds, to in run_block.moved_by_resume(self.run, self.att["k"]):
                self.thrown(label, seconds, "the attempt before this one was broken off", to)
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
            out = super().finish()
        finally:
            if self.ahead is not None:
                self.ahead.end()
            self.end_block("the walk is at its end")
        if self.older:
            out[run_block.NOT_EARLY] = [{"name": r["name"], "why": r[run_block.NOT_EARLY]} for r in self.trace if run_block.NOT_EARLY in r]
            out["thrown_away"] = run_block.thrown_away(self.run, {r["name"] for r in self.trace if r["code"] == 0 or r["recovered"] is not None})
        if run_block.players_stay(self.si):
            out["cut_short"] = [{"name": r["name"], **{k: r[k] for k in ("cut", "no_players") if k in r}} for r in self.trace if "cut" in r or "no_players" in r]
        return {**out, "closed": run_close.entry(self.run)} if os.path.lexists(self.run / run_chain.CLOSED) else out

    def end_ahead(self) -> None:
        if self.ahead is not None:
            ahead, self.ahead = self.ahead, None
            ahead.close()
            print(f"the parallel audit took {ahead.took():.0f} s, and all its processes have ended", flush=True)

    def launch(self, request: dict, log: Path, reserve: int, need: int, popen: Any = None) -> dict:
        """VN's, the only place that starts a GPU job: nothing of the audit is left by then. In a run with blocks a block's conductor
        starts the generations."""
        self.end_ahead()
        if popen is None and "block" in self.si and request["label"] != "I":
            popen = functools.partial(self.begin, request["label"])
        try:
            return super().launch(request, log, reserve, need, *(() if popen is None else (popen,)))
        finally:
            said = log.read_text(errors="replace") if self.older and log.exists() else ""
            if (lost := run_block.not_used(said, self.TAG)) is not None:
                self.thrown(request["label"], lost["seconds"], lost["why"], lost["to"])
            if (why := run_block.not_early(said, self.TAG)) is not None:
                print(f"{request['label']}: no player had begun before its turn: {why or 'its log does not say why'}", flush=True)
            if self.block is not None and not self.block.goes_on:
                self.end_block(self.block.why or f"{request['label']} was refused, stopped or failed")

    # Players that play before their job's turn (scripts/run_block.py)
    @property
    def older(self) -> bool:
        return run_block.older_net(self.si)

    @staticmethod
    def unfinished(run: Path) -> list[Path]:
        """Also what players have played before the turn of a job that never had one."""
        return [*vp_control.Run.unfinished(run), *run_block.early_folders(run)]

    @staticmethod
    def thrown(label: str, seconds: float, why: str, to: str) -> None:
        print(f"{label}: {seconds} s of play before its turn are thrown away ({why}): they lie in {to}", flush=True)

    def occupied(self, dest: Path) -> bool:
        """Early play is no output: the job at its turn or its conductor sees to it."""
        return super().occupied(dest) and not (self.older and run_block.only_early(dest))

    def meanwhile(self, label: str) -> None:
        """Names the players that have written nothing for so long that they may hang, those of the job that runs and those of the next one."""
        if not self.older or label == "I" or time.monotonic() - self.looked < LOOK_S:
            return
        self.looked, now = time.monotonic(), time.time()
        k = [j["label"] for j in self.plan].index(label)
        found: dict[tuple[str, int], int] = {}
        for i, spec in enumerate(self.plan[k:k + 2]):
            folder, players = self.dest(spec), self.CHECKS.t.lines[spec["line"]].settings["collect_procs"]
            if i == 0 or run_block.still_plays(folder):
                found |= {(spec["label"], p): s for p, s in run_block.silent(folder, players, self.began if i == 0 else now, now).items()}
        for (name, p), s in found.items():
            if (name, p) not in self.silent or (s - self.silent[name, p]) * NS >= SAY_EVERY_NS:
                self.silent[name, p] = s
                print(f"SILENT PLAYERS: {name}: player {p} has written nothing for {s} s. Nothing is stopped for that", flush=True)
        for name, p in [x for x in self.silent if x not in found]:
            del self.silent[name, p]
            print(f"{name}: player {p} writes again, or has ended", flush=True)

    # Blocks (scripts/run_block.py)
    def puts_away(self, child: Any) -> None:
        """Where players may load ahead, the group of a block that goes on can hold the next job. That nothing of this one is left in it, the conductor has seen
        (rl_run_block.alone_again)."""
        if not isinstance(child, run_block.Job):
            super().puts_away(child)
        elif not (child.block.goes_on and self.si["block"].get("players_ahead")):
            run_block.ends(child)

    def begin(self, label: str, argv: list[str], **popen: Any) -> run_block.Job:
        """The job in the open block, or in a new one when there is none or that one is over."""
        self.playing, log = None, str(popen["stdout"].name)
        self.began = time.time()
        more: dict[str, Any] = {"next": self.next_job(label)} if self.si["block"].get("players_ahead") else {}
        if self.older:
            more["folder"] = str(self.dest(next(j for j in self.plan if j["label"] == label)))
        if self.block is not None:
            job = self.block.begins(label, argv, log, **more)
            if isinstance(job, run_block.Job):
                self.playing = job
                return job
            if self.block.said is not None:
                more["said"] = self.block.said
            self.end_block(job)
        if self.cut is not None:
            more["cut"] = self.cut
        self.block = run_block.Block(run_block.argv(self.si, self.start_hash, "--own-gpu" in argv), **popen)
        self.playing = self.block.first(label, argv, log, **more)
        return self.playing

    def next_job(self, label: str) -> dict | None:
        """The generation after this one, for the conductor to start ahead (rl_run_block.Ahead); None: this one is the run's last. ``after``: the file that says that the
        players of this one have ended, so that two crews never meet on the card."""
        k = [j["label"] for j in self.plan].index(label)
        here, after = self.plan[k], next(iter(self.plan[k + 1:]), None)
        return None if after is None else {"label": after["label"], "argv": self.argv(after), "after": str(self.dest(here) / "collect" / (run_block.PLAYERS_ENDED if run_block.seals_beside_ends(self.si) else "manifest.json")),
                                           "unless": str(self.marker), **({"folder": str(self.dest(after))} if run_block.players_stay(self.si) else {})}

    def end_block(self, why: str) -> None:
        """Nothing is said of a block whose first job was refused: it made nothing, and ``waits`` speaks of the refusals. A line here for every
        try would stand after that one, and whoever watches the end of the log would not see that the run waits for the GPU. The reason stands there before anything is
        ended, because that may take minutes, or fail."""
        if self.block is not None:
            block, self.block = self.block, None
            refused = block.made == 1 and self.playing is not None and self.playing.returncode == 8
            if not refused:
                print(f"the block is over after {block.made} of at most {self.si['block']['generations']} generations: {why}", flush=True)
                if run_block.players_stay(self.si):
                    self.cut = why if block.made < self.si["block"]["generations"] else None
                    self.limited = self.limited + 1 if why.startswith(run_block.LIMIT) else 0
                    if self.limited and self.limited % LIMITED == 0:
                        print(f"BLOCKS CUT SHORT: the last {self.limited} blocks ended at a memory limit. Nothing is stopped for that. The last one: {why}", flush=True)
            block.end()

    def admission(self, log_text: str, code: int) -> None:
        if "block" in self.si and run_block.told(log_text, self.TAG):
            run_block.admission(log_text, code, self.TOOL, self.TAG, self.GATE_PASSES)
        else:
            super().admission(log_text, code)

    def admitted(self, log_text: str) -> bool:
        with contextlib.suppress(ValueError):
            self.admission(log_text, 0)
            return True
        return False

    def in_its_place(self, spec: dict, rec: dict, log_text: str, done: bool) -> None:
        """Every generation of a run with blocks was made inside one, and none was made there out of its turn. Where players may load ahead, the log of one that
        is sealed says of how many that is so."""
        at = run_block.place(log_text, self.TAG) if spec["kind"] == "generation" else None
        check(rec.get("block") == at or rec.get("recovered") is not None, "the job's place in its block")
        if at is None:
            check(spec["kind"] != "generation" or not self.admitted(log_text), "a generation outside a block")
            return
        self.trace[-1]["block"] = at
        before = self.trace[-2] if len(self.trace) > 1 else {}
        check(run_block.follows(self.trace[-1], before, spec["label"], self.si["block"]["generations"]), f"{spec['label']} says {at}, which follows on nothing")
        stats = self.dest(spec) / "collect/stats.json"
        if self.si["block"].get("players_ahead") and done and stats.exists():
            loaded = self.trace[-1]["players_ahead"] = run_block.ahead(log_text, self.TAG)
            check(loaded == read(stats).get("loaded_ahead", 0), f"{loaded} players had loaded ahead by the log of {spec['label']}, and not by its sealed collect")
            if self.older:
                early = self.trace[-1]["played_ahead_s"] = run_block.early_s(log_text, self.TAG)
                check(early == read(stats).get("played_ahead", {}).get("seconds"),
                      f"players had played for {early} s before the turn of {spec['label']} by its log, and not by its sealed collect")
                if (why := run_block.not_early(log_text, self.TAG)) is not None:  # the line pays for the older net, and got nothing for it here
                    check(why != "", f"no player had begun before the turn of {spec['label']}, and its log does not say why")
                    self.trace[-1][run_block.NOT_EARLY] = why
        if run_block.players_stay(self.si):
            said = run_block.said_ahead(log_text, self.TAG)
            self.trace[-1] |= {k: said[k] for k in ("cut", "no_players") if k in said}  # also of a job that made nothing: the block before it is over all the same
            if done and stats.exists():
                self.stayed(spec, at, said, read(stats).get("stays"))

    @staticmethod
    def stayed(spec: dict, at: dict, said: dict, stays: dict | None) -> None:
        """In a run whose block is one job every generation is played by its players: the first of a block is their first, and so on. A generation without them is alone in its block, and its
        log says why. ``said``: run_block.said_ahead; ``stays``: of the sealed collect."""
        plays, why = said.get("plays"), said.get("no_players")
        check((None if stays is None else stays["plays"]) == plays, f"the players of {spec['label']} say {stays}, and its log says {plays} generations")
        check(plays == at["index"] + 1 if why is None else plays is None and at["index"] == 0, f"{spec['label']}, number {at['index']} of its block, is generation {plays} of its players: {why}")

    def audit(self, spec: dict) -> dict:
        key = (run_ahead.audit, spec["line"], spec["generation"])
        return self.ahead.take(*key) if self.ahead is not None and key in self.ahead else super().audit(spec)

    def values(self, line: str, g: int) -> Any:
        key = (run_ahead.values, line, g)
        return self.ahead.take(*key) if self.ahead is not None and key in self.ahead else super().values(line, g)


def programs_at(named: Any, run: Path) -> Path:
    from chess_anti_engine.simple_rl.compiled_forward import CACHE

    at = Path(str(named))
    check(at.is_absolute() and at.name == CACHE and ".." not in at.parts and at.parent != run.parent and not at.is_relative_to(run), f"{PROGRAMS}: a folder {CACHE} in a folder of its own, beside the runs")
    of = [str(x) for x in at.resolve().parents if (x / "start.json").exists()]
    check(not of, f"{PROGRAMS}: {at} lies in the run {', '.join(of)}, and would be emptied there")
    return at


def shares_programs(loop: Path, at: Path) -> None:
    """The line's folder of compiled programs is the one that the permit names."""
    own = loop / at.name
    if not os.path.lexists(own):
        own.symlink_to(at)
    check(own.is_symlink() and own.readlink() == at, f"{own} is not the link to {at}")


@contextlib.contextmanager
def _hidden_card(offline: bool) -> Generator[None]:
    """A verify may be started with ``CUDA_VISIBLE_DEVICES=`` (empty), so that the GPU gate does not take it for GPU work and hold back
    the next link's jobs. ``tied_control.source`` refuses that environment, because the jobs of a run would not see the card. A verify
    starts none: the setting is put aside while the permit is checked, which reads files only, and holds again for the recount."""
    hidden = offline and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    if hidden:
        del os.environ["CUDA_VISIBLE_DEVICES"]
    try:
        yield
    finally:
        if hidden:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""


class Command:
    """What vn_control.command and vo_operator.before_permit ask of a run's supervisor, for one table. ``offline``: for a verify."""

    def __init__(self, checks: Checks | None = None, offline: bool = False) -> None:
        self.checks, self.offline = checks, offline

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
        more = {}
        if checks.link is not None:
            run_chain.permitted(a.get("line_permit"), a["revision"], checks.t, checks.definition, checks.link)
            more = {"line_permit": a["line_permit"]}
            if run_identity.FIELD in a:
                more[run_identity.FIELD] = run_identity.played(a[run_identity.FIELD], a)
            if PROGRAMS in a:
                check(checks.t.run_change.get("forward_form", "module") != "module", f"{PROGRAMS}: this table's players run no compiled net")
                more[PROGRAMS] = str(programs_at(a[PROGRAMS], Path(a["run"])))
        with _hidden_card(self.offline):
            start = vp_control.registered_start({k: x for k, x in a.items() if k not in more}, checks, recount_decision)
        if checks.t.seal_beside_ends:
            more["seal_beside_ends"] = True
        if checks.t.block is not None:
            more["block"] = dict(checks.t.block)
            if checks.t.block.get("players_ahead"):
                more["players_ahead"] = checks.players_ahead(start["parent"], start["table"])
        return {**start, **more, "definition": dict(checks.definition), "shared_need_mib": checks.shared_need_mib(start["parent"], start["table"])}

    def plan_of(self, si: dict) -> list[dict]:
        return self.Run.planned(si)

    def claim_need(self, si: dict, jobs: list[dict]) -> int:
        """For vo_operator.before_permit, which asks here what else the claim will refuse."""
        self.only_a_claim(si)
        return vp_control.claim_need(si, jobs, self.Run.CHECKS.LIMITS)

    @staticmethod
    def canonical(action: str, permit: str, pin: str, start_sha: str | None = None) -> list[str]:
        return vn_control.canonical(action, permit, pin, start_sha, CONTROL)

    def only_a_claim(self, a: dict) -> None:
        """What a claim asks and a resume or a verify does not: the GPU, and what may change from one day to the next."""
        checks = self.Run.CHECKS
        checks.fits_the_card(a["parent"], a["table"])
        checks.say_hours(a["parent"])
        if run_identity.FIELD in a:
            run_identity.still(a[run_identity.FIELD], a["gpu_python"])
        if PROGRAMS in a:
            check(Path(a[PROGRAMS]).parent.is_dir() and not Path(a[PROGRAMS]).is_symlink(), f"{PROGRAMS}: {a[PROGRAMS]} needs a parent folder that is there, and is no link itself")
        if checks.link is not None:
            run_chain.may_claim(a, checks.t, time.time_ns())
            chain = a["parent"]["chain"]
            if not chain["links"] and checks.t.chain is not None and checks.t.chain.readings:
                run_reading.nets_there(chain["fork"], [chain["fork"]["base"] - 3 + j for j in range(4)])
            for x in [*read(Path(a["line_permit"]["file"]))["skipped"], *run_chain.passed_by(Path(a["run"]), chain)]:
                run_close.may_skip(Path(a["run"]).parent / x)

    def claim(self, a: dict, argv: list[str]) -> int:
        """A link's holds a lock beside the links until it ends (``run_chain.claim_lock``)."""
        checks = self.Run.CHECKS
        if checks.link is None:
            self.only_a_claim(a)
            return vp_control.claim(a, argv, self.Run)
        with run_chain.claim_lock(Path(a["run"]), a["parent"]["chain"]).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("another claim of the line is at work") from exc
            self.only_a_claim(a)
            return vp_control.claim(a, argv, self.Run)

    def recount(self, a: dict, seal: str) -> dict:
        out, checks = vp_control.recount(a, seal, self.Run), self.Run.CHECKS
        run = Path(a["run"])
        if (late := read(run / "end.json").get(run_block.NOT_EARLY)) is not None:
            out[run_block.NOT_EARLY] = {"times": len(late), "why": dict(collections.Counter(x["why"] for x in late))}
        if (lost := read(run / "end.json").get("thrown_away")) is not None:
            out["thrown_away"] = {"times": len(lost), "seconds": round(sum(x["seconds"] for x in lost), 1), "beside": "other jobs: in no job's time"}
        if (cut := read(run / "end.json").get("cut_short")) is not None:
            out["cut_short"] = {"times": len(cut), "why": dict(collections.Counter(x.get("cut") or x["no_players"] for x in cut))}
        if checks.link is None:
            return out
        si = run_chain.counted(read(run / "start.json"), run)
        chain = run_chain.grown(run, seal, checks.CONTROL, si, read(run / "end.json"))
        due = run_chain.due(chain, checks.t)
        return {**out, "chain": chain, "generation": run_chain.generation(chain), "reading_due": None if due is None else due + 1,
                "decides": "nothing: a chain's readings decide whether its line goes on (scripts/run_reading.py)"}


def main(this: Any = None) -> int:
    if sys.argv[1:2] == ["close"]:
        return run_close.command(Command())
    return vn_control.command(this or Command(offline=sys.argv[1:2] == ["verify"]))


if __name__ == "__main__":
    sys.exit(main())
