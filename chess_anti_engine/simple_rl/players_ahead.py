"""Collect processes that start while the net they will play with is still being made.

A collect process takes some twenty seconds to its first move: the interpreter, torch, the card, the programs of the compiled forward. Only
the last few need its net. A ``Crew`` is started while the learn step before the collect still runs. Its processes do what the processes
of the collect that has just been sealed did when they started, with that collect's settings, positions and net, and then wait.
``collect.collect_generation(crew=...)`` gives each its own ``ProcSpec`` in place of starting a process with it.

What holds:

- **The games are those of processes that start then.** From its spec on a waiting process runs their code (``collect._play_proc``), in their
  order: it seeds, loads the net from the checkpoint and makes the search weights of it. These are written into the programs that run already
  and compared one by one (``compiled_forward.takes``), and every program's answers are compared with the exact net's before the first game.
- **It never plays with the net that it loaded with.** It knows no other until its spec comes, plays nothing without one, and takes a
  checkpoint only when the file is the one whose digest came with the spec: the caller's reading of the sealed net.
- **It leaves nothing behind.** It dies with the process that started it, also with one that is killed, and ends by itself when the other end of
  its link is closed. An exit of that process closes it first, and only then waits for its children.
- **It says so.** ``done.json`` and stats.json have ``loaded_ahead`` for a process that loaded ahead, and for no other.

The processes hold memory on the card while they wait, beside whatever runs there: whoever starts a crew makes sure of the room
(scripts/rl_run_block.py).

A crew can also **begin to play before its collect is asked for** (``begins``), when the net that is to play is there already: in a line whose generations are
played by the net of the one before the last. It gets a ``Part``: the plan of the collect, drawn from the files that are sealed by then. Whoever asks for
the collect draws that anew and goes on with the crew only if both are the same in everything (``other``); ``collect_generation`` compares once more and raises.
Until then nothing is sealed, and what such a crew has played is worth nothing without a collect that takes it.

A crew that **stays** (``Crew(specs, stays=True)``, off by default) plays several generations. Its processes do not end after one: each says that it is idle, and waits for
its part of the next. ::

    with Crew.of(sealed, g, net, settings, stays=True) as crew:   # they load once
        while crew.unfit() is None:                               # lost, still at play, or loaded from other code: end the crew, and new processes play
            crew.begins(Part.drawn(...), log)                     # or let ``collect_generation`` give them their part at its turn
            crew.says(log)
            with collect.Leaving() as leaving:
                collect.collect_generation(..., crew=crew, leaving=leaving)
                leaving.gone()                                    # each is idle (``collect.PLAYERS_IDLE``); they still hold the card

- **Each generation is that of processes that start for it.** Every part goes the whole way that the first one goes: the seeds are set, the net is read from the file whose
  digest came with it, its weights go into the running programs in place and are compared bit by bit, as the loaded net is with the file, and every program answers for
  the exact net's positions before the first game. Counters are differences, or start again (``compiled_forward.counts_anew``).
- **It says so.** ``stays`` in done.json, stats.json and the caller's log: which generation of theirs this is, what was compared, and what the process holds of memory and files.
- **Nothing depends on it.** One that ends, whatever its exit code, that gives no sign of life while it plays, or that is late to say that it is idle is ``lost``, and the
  crew ends with it. The next generation needs nothing but sealed files, and any processes can play it."""
from __future__ import annotations

import contextlib
import gc
import importlib
import multiprocessing
import os
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields
from multiprocessing import util
from multiprocessing.connection import Connection, wait
from pathlib import Path
from typing import Any

from chess_anti_engine import tablebase
from chess_anti_engine.simple_rl import collect, compiled_forward
from chess_anti_engine.simple_rl.collect import CollectSettings, ProcSpec
from chess_anti_engine.simple_rl.common import exit_after_durable_outputs, sha256_file, write_json_atomic

#: What a process has in common with the spec that it gets: all that it has loaded by. The other fields are the generation's own.
SAME = ("proc", "settings", "sf_factory", "torch_threads", "run_dir", "parent_pid", "block")
#: What ``collect._play_proc`` imports, beside the network.
PLAYS_WITH = ("chess_anti_engine.replay.shard", "chess_anti_engine.selfplay", "chess_anti_engine.mcts.gumbel_c")
#: Of a process that stays: for how long it may load, or play without writing a turn, and how long after its last record it may take to say that it is idle.
SILENT_S, LATE_S = 300.0, 60.0
#: At most this much counts between two looks at them: whoever was stopped itself, or did something else, has not seen that nothing happened.
LOOK_S = 5.0


def loaded_by(spec: ProcSpec) -> list[Any]:
    return [getattr(spec, k) for k in SAME]


@dataclass(frozen=True)
class Loaded:
    """What a process has when it gets its spec: the evaluator whose programs run (None: the net is loaded when it comes), and what
    its record says of it."""

    evaluator: Any
    record: dict[str, Any]
    plays: int = 0  # of a process that stays: which of its generations this is, from 1. 0: it ends after this one
    compared: dict[str, int] = field(default_factory=dict)  # of a process that stays: how many tensors were compared, with the ``file`` and in the running ``programs``
    leaf_cache: dict[str, int] = field(default_factory=dict)  # of one that stays and keeps leaves (mcts/leaf_cache.py): how many answers it ``held`` from the generation before, and how many were ``left`` with the new net

    def stays(self) -> dict[str, Any]:
        """What the record of a process that stays says of it."""
        return {"plays": self.plays, "compared": self.compared, **({"leaf_cache": self.leaf_cache} if self.leaf_cache else {}), **holds()}


def holds() -> dict[str, int]:
    """What this process holds: its memory, the part of it that no file backs, the most it ever had, and its open files. If it has opened the card, also what torch keeps
    there and how often it has asked the driver for more memory, of the card and pinned."""
    status = dict(x.split(":", 1) for x in Path("/proc/self/status").read_text().splitlines())
    out = {name: int(status[k].split()[0]) >> 10 for name, k in (("rss_mib", "VmRSS"), ("anon_mib", "RssAnon"), ("peak_rss_mib", "VmHWM"))}
    out["files"] = len(os.listdir("/proc/self/fd"))
    torch = sys.modules["torch"]
    if torch.cuda.is_initialized():
        out |= {"card_mib": torch.cuda.memory_reserved() >> 20, "card_requests": torch.cuda.memory_stats()["num_device_alloc"],
                "pinned_requests": torch.cuda.host_memory_stats()["num_host_alloc"]}
    return out


def can_begin_early(settings: CollectSettings) -> bool:
    """Whether a collect's games can begin before it is asked for: those that start at the book's openings, against itself. The others need what only the collect
    itself works out."""
    return not (settings.carry_games or settings.start_lines or settings.sf_opponent_one_in)


@dataclass(frozen=True)
class Part:
    """All that says which games a collect plays, how and with which net: its plan, its openings in their order, and what each process is told."""

    plan: dict[str, Any]
    starts: str
    specs: list[ProcSpec]

    @classmethod
    def drawn(cls, *, gen_dir: Path, generation: int, checkpoint: Path, train_jsonl: Path, settings: CollectSettings, pause_markers: Sequence[Path] = ()) -> Part:
        """As ``collect.collect_generation`` draws it with the same arguments. Reads only, and only what the generation before has sealed."""
        if not can_begin_early(settings):
            raise ValueError("a crew plays before its collect is asked for only games that begin at the book's openings, against itself")
        collect.validate_settings(settings)
        openings, before, _, _ = collect.draw_openings(gen_dir, generation, train_jsonl, settings)
        return cls(collect._plan(settings, generation, checkpoint, openings, before), "".join(row["line"] + "\n" for row in openings),
                   collect.proc_specs(settings, gen_dir=gen_dir, generation=generation, checkpoint=checkpoint, openings=openings, pause_markers=pause_markers))

    def other(self, than: Part) -> list[str]:
        """The names of what is not the same in both."""
        out = [f"plan.{k}" for k in sorted({*self.plan, *than.plan}) if self.plan.get(k) != than.plan.get(k)]
        out += ["starts"] if self.starts != than.starts else []
        if len(self.specs) != len(than.specs):
            return [*out, "the number of processes"]
        return out + [f"process.{f.name}" for f in fields(ProcSpec) if any(getattr(a, f.name) != getattr(b, f.name) for a, b in zip(self.specs, than.specs, strict=True))]


def writes_to(path: str) -> None:
    """This process's output, and that of every process it starts from now on, goes to the end of ``path``."""
    for stream in (sys.stdout, sys.stderr):
        stream.flush()
    to = os.open(path, os.O_WRONLY | os.O_APPEND)
    for fd in (1, 2):
        os.dup2(to, fd)
    os.close(to)


def _close(links: list[Connection]) -> None:
    for x in links:
        x.close()


def _sends(link: Connection, word: Any) -> None:
    with contextlib.suppress(OSError):  # one that is gone: whoever waits for it sees its exit code
        link.send(word)


def _signs(spec: ProcSpec) -> list[tuple[str, int, int]]:
    """Signs of life of a process at play: it writes in its folder at every turn (collect._Journal)."""
    with contextlib.suppress(FileNotFoundError):  # not there yet, or a file was just put in its place
        return sorted((p.name, (at := p.stat()).st_mtime_ns, at.st_size) for p in spec.proc_dir.iterdir())
    return []


class Crew:
    """The processes of a later collect. Use it as a context manager: then none of them outlives its use."""

    def __init__(self, specs: Sequence[ProcSpec], stays: bool = False) -> None:
        """``specs``: those of the collect that was sealed last (``of``), one for each process. ``stays``: they play several generations."""
        if not specs or any(s.settings.collect_evaluator != "per-process" or s.settings.sf_opponent_one_in for s in specs):
            raise ValueError("processes can load ahead when each has a network of its own and plays its whole share at once")
        if stays and any(s.settings.carry_games for s in specs):
            raise ValueError("processes that stay are seen to live by the journal of their games, and carried games have none: they have to be off")
        ctx = multiprocessing.get_context("spawn")  # as collect._run_procs
        self.specs, self.children, self.links = list(specs), [], []
        self.reports: list[dict[str, Any]] = []  # of the processes that have loaded, in their order
        self.checkpoint_sha256 = ""  # of the net that they will play
        self.output: str | None = None  # where the processes write from their spec on; None: where they do
        self.logs: dict[str, int] = {}  # of processes that stay: each file that was named for that, and for which of their generations first
        self.why: str | None = None  # what ``lost`` has found. Of processes that stay it holds for good
        self.part: Part | None = None  # what they play already
        self.began = 0.0  # when they got it (time.perf_counter)
        self.played_seconds: float | None = None  # how long they had played by then when their collect was asked for
        self.passes_on: Callable[[], None] | None = None  # called when they have ended: their words, which went elsewhere, into the caller's log
        self.stays, self.code = stays, collect.code_identity() if stays else {}  # the code that they load
        self.turn = 0  # how many generations they were given
        self.given: list[ProcSpec] = []  # the last one's
        self.idle: dict[int, dict[str, Any]] = {}  # who has said that it is idle after that one, and what it holds
        self._quiet: dict[int, tuple[list[Any], float]] = {}  # the last signs of life of the others, and for how long there was no new one
        self._over: set[int] = set()  # who has written its last record
        self._looked = 0.0
        util.Finalize(self, _close, (self.links,), exitpriority=0)  # before an exit joins its children: one that still waits would hold it up for ever
        try:
            for s in self.specs:
                ours, theirs = ctx.Pipe()
                self.links.append(ours)
                with theirs:
                    child = ctx.Process(target=_main, args=(s, theirs, time.monotonic(), stays), name=f"simple_rl_collect_{s.proc:02d}")
                    child.start()
                    self.children.append(child)
        except BaseException:
            self.end()
            raise

    @classmethod
    def of(cls, gen_dir: Path, generation: int, checkpoint: Path, settings: CollectSettings, stays: bool = False) -> Crew:
        """The processes of the sealed collect in ``gen_dir``, which played ``checkpoint``, as they were at its start."""
        lines = [{"line": x} for x in (gen_dir / "starts.txt").read_text().splitlines()]
        return cls(collect.proc_specs(settings, gen_dir=gen_dir, generation=generation, checkpoint=checkpoint, openings=lines), stays)

    def lost(self) -> str | None:
        """Waits until every process has loaded or one is lost. Which one, or None. Nothing depends on a crew that has lost one: end it, and the collect
        starts its own processes. Of a crew that stays also one that hangs or is late: only asking again and again finds that. Such a crew that was lost once
        remains so, whoever asks: a word out of its turn, say, is read only once."""
        if not self.stays or self.why is None:
            self.why = self._loss()
        return self.why

    def _loss(self) -> str | None:
        for ours, child, spec in list(zip(self.links, self.children, self.specs, strict=True))[len(self.reports):]:
            if self.stays and not any(ours.poll(1.0) for _ in range(max(1, round(SILENT_S)))):
                return f"collect process {spec.proc} has not loaded after {SILENT_S:.0f} s"
            try:
                self.reports.append(ours.recv())
            except (EOFError, OSError):
                child.join(5)
                return f"collect process {spec.proc} ended while it loaded (exit code {child.exitcode})"
        if self.stays:
            return self._lost_since()
        well = (None,) if self.part is None else (None, 0)  # one that has played its part has ended
        gone = [(spec.proc, child.exitcode) for child, spec in zip(self.children, self.specs, strict=True) if child.exitcode not in well]
        return f"collect process(es) ended while they {'waited' if self.part is None else 'played'} (process, exit code): {gone}" if gone else None

    def _lost_since(self) -> str | None:
        """``lost``, of processes that stay and have loaded. None of them ends by itself, not even with 0."""
        cut: set[int] = set()
        for ours, child, spec in zip(self.links, self.children, self.specs, strict=True):
            try:
                while ours.poll():
                    word = ours.recv()
                    if spec.proc in self.idle or [word["generation"], word["plays"]] != [self.given[0].generation, self.turn]:
                        return f"collect process {spec.proc} says that it is idle out of its turn: {word}"
                    self.idle[spec.proc] = word
            except (EOFError, OSError):
                child.join(5)
                cut.add(spec.proc)
        gone = [(s.proc, c.exitcode) for c, s in zip(self.children, self.specs, strict=True) if c.exitcode is not None or s.proc in cut]
        if gone:
            return f"collect process(es) ended while they {'waited' if self.at_rest else 'played'} (process, exit code): {gone}"
        now = time.monotonic()
        passed, self._looked = min(now - self._looked, LOOK_S), now
        for s in self.given:
            if s.proc in self.idle:
                continue
            signs, (last, quiet) = _signs(s), self._quiet.get(s.proc, ([], 0.0))
            names = {x[0] for x in signs}
            quiet = 0.0 if signs != last or collect.PAUSED_ACK in names else quiet + passed
            self._quiet[s.proc] = signs, quiet
            if names & {collect.PROC_DONE, collect.DRAINED}:
                self._over.add(s.proc)
            if s.proc in self._over and quiet > LATE_S:
                return f"collect process {s.proc} has not said for {quiet:.0f} s after its last record that it is idle"
            if quiet > SILENT_S:
                return f"collect process {s.proc} has written nothing for {quiet:.0f} s"
        return None

    @property
    def at_rest(self) -> bool:
        """Of a crew that stays: each has said that it is idle, or none has been given anything yet."""
        return len(self.idle) == len(self.given)

    def rests(self) -> str | None:
        """Of a crew whose collect has every last record: waits until each has said that it is idle, or one is lost: why, or None. Then they can be given the next one."""
        self._over = {s.proc for s in self.given}  # the seal takes their folders away, and with them those records
        while (why := self.lost()) is None:
            if self.at_rest:
                self.part = None
                return None
            wait(self.at_play(), timeout=1.0)
        return why

    def unfit(self) -> str | None:
        """Why a crew that stays cannot be given a generation now, or None. For a caller that then ends it; ``begins`` and ``plays`` raise it."""
        if (why := self.lost()) is not None:
            return why
        if self.part is not None or not self.at_rest:
            return f"generation {self.given[0].generation} is still theirs"
        if (code := collect.code_identity()) != self.code:
            return f"they have loaded other code than what is there now: {self.code} and {code}"
        return None

    def begins(self, part: Part, output: str | None = None) -> None:
        """They play ``part``, before their collect is asked for. Its folder must not be there: what is found in it later was played by them. ``output``: they
        write to its end from now on; None: where they do, which must not be the log of a generation that they have played before."""
        if self.stays:
            self._can_begin(self.output if output is None else output)
        self.fits(part.specs, part.plan["checkpoint_sha256"])
        if output is not None:
            self.output = output
        gen_dir = Path(part.specs[0].gen_dir)
        gen_dir.mkdir()
        write_json_atomic(gen_dir / collect.PLAN, part.plan)
        Path(part.specs[0].starts_path).write_text(part.starts)
        if self.stays:
            self._goes_on(part.specs)
        else:
            self.plays(part.specs)
        self.part, self.began = part, time.perf_counter()

    def _can_begin(self, output: str | None) -> None:
        """Raises unless processes that stay can be given a part now and write into ``output`` from then on. The log of a generation that they have played is sealed."""
        if (why := self.unfit()) is not None:
            raise RuntimeError(why)
        if output is not None and self.logs.setdefault(os.path.realpath(output), self.turn + 1) <= self.turn:
            raise ValueError(f"they would go on writing into {output}, the log of a generation that they have played")

    def at_play(self) -> list[Any]:
        """What becomes readable when one of the processes that still run ends, or one that stays says that it is idle (multiprocessing.connection.wait)."""
        idle = [ours for ours, s in zip(self.links, self.specs, strict=True) if s.proc not in self.idle] if self.stays else []
        return [c.sentinel for c in self.children if c.exitcode is None] + idle

    def other(self, plan: dict[str, Any], starts: str, specs: list[ProcSpec]) -> str | None:
        """Why what they play is not this, a ``Part``'s three, or None."""
        if self.part is None:
            return "they play nothing"
        differs = self.part.other(Part(plan, starts, specs))
        return f"it was played by another plan than the one at its turn, which differs in {', '.join(differs)}" if differs else None

    def says(self, output: str) -> dict[str, Any]:
        """What the caller's log says of a crew that has loaded. From their specs on the processes write to the end of ``output`` too, but not those that
        play already (``passes_on``). Of a crew that stays each generation has a log of its own."""
        self.output = output
        out: dict[str, Any] = {"players": len(self.children), "loading_seconds": max(r["loading_seconds"] for r in self.reports)}
        if self.stays:
            out["plays"] = self.turn + (self.part is None)
            self.logs.setdefault(os.path.realpath(output), out["plays"])
            if out["plays"] > 1:
                out["loading_seconds"] = 0.0
        if self.part is not None:
            self.played_seconds = out["played_seconds"] = round(time.perf_counter() - self.began, 3)
        return out

    def fits(self, specs: Sequence[ProcSpec], checkpoint_sha256: str) -> None:
        """Raises unless every process has loaded what its spec asks for. ``checkpoint_sha256``: the digest that their net must have."""
        why = self.lost()
        if why is None and [loaded_by(s) for s in specs] != [loaded_by(s) for s in self.specs]:
            why = "the collect processes that were started ahead have loaded for other settings than the collect's"
        if why is not None:
            raise RuntimeError(why)
        self.checkpoint_sha256 = checkpoint_sha256

    def plays(self, specs: Sequence[ProcSpec]) -> None:
        """Give each process its spec. One that is gone cannot take it: whoever waits for the processes sees its exit code."""
        if self.stays:
            self._can_begin(self.output)
            return self._goes_on(specs)
        for ours, spec in zip(self.links, specs, strict=True):
            with ours, contextlib.suppress(OSError):
                ours.send((spec, self.checkpoint_sha256, self.output))

    def _goes_on(self, specs: Sequence[ProcSpec]) -> None:
        """To processes that stay. One that hangs does not take its spec, and the pipe may be too small for it: nobody waits for that here (``lost`` sees it)."""
        self.turn, self.given, self.idle = self.turn + 1, list(specs), {}
        self._quiet, self._over, self._looked = {}, set(), time.monotonic()
        self.played_seconds = self.passes_on = None
        for ours, spec in zip(self.links, specs, strict=True):
            threading.Thread(target=_sends, args=(ours, (spec, self.checkpoint_sha256, self.output)), daemon=True).start()

    def end(self) -> None:
        """No process of the crew is left after this."""
        if self.stays:  # their ends of the links first: a thread may still write into ours
            collect._stop_children(self.children)
        _close(self.links)
        collect._stop_children(self.children)

    def __enter__(self) -> Crew:
        return self

    def __exit__(self, *_: object) -> None:
        self.end()


def _loads(spec: ProcSpec) -> Any:
    """Everything that a process loads and that does not depend on its net. Returns the evaluator of a compiled net, whose programs have run."""
    for name in PLAYS_WITH:
        importlib.import_module(name)
    tablebase.get_label_tablebase(spec.settings.syzygy)  # it stays open for the process
    if spec.settings.forward_form == compiled_forward.MODULE:
        return None
    search = collect.build_configs(spec.settings, collect._arch(Path(spec.checkpoint)), Path(spec.starts_path))["search"]
    return collect._own_network(spec, search)[1]


def _main(spec: ProcSpec, link: Connection, begun: float, stays: bool = False) -> None:
    """Entry point of a process that loads ahead."""
    collect._enter_proc(spec)
    evaluator = _loads(spec)
    loaded = time.monotonic()
    record = {"net_sha256": sha256_file(Path(spec.checkpoint)), "loading_seconds": round(loaded - begun, 3)}
    word, plays = record, 0
    while True:
        sys.stdout.flush()  # whoever reads that it has loaded, or is idle, finds its words
        sys.stderr.flush()
        try:
            link.send(word)
            mine, sha256, output = link.recv()
        except (EOFError, OSError):
            exit_after_durable_outputs(1)  # nobody is there any more to play for; and whoever is all the same must not take it for one that has played
        if not stays:
            link.close()
        if output is not None:
            writes_to(output)
        if loaded_by(mine) != loaded_by(spec):
            raise RuntimeError(f"collect process {spec.proc} has loaded for other settings than those it is to play with")
        own = sha256_file(Path(mine.checkpoint))  # its own reading: the one that its rows name (replay/shard.py's model_sha256)
        if own != sha256:
            raise RuntimeError(f"{mine.checkpoint} is not the net that collect process {spec.proc} was told to play")
        record["waited_seconds"] = round(time.monotonic() - loaded, 3)
        plays += stays
        collect._play_proc(mine, checkpoint_sha256=own, ahead=Loaded(evaluator, record, plays))
        if not stays:
            exit_after_durable_outputs(0)  # as collect._proc_main
        gc.collect()  # what the play has left in rings, before anybody counts what this process holds
        loaded, word = time.monotonic(), {"generation": mine.generation, "plays": plays, **holds()}
        record = {"net_sha256": own, "loading_seconds": 0.0}  # it has the net that it has just played
        print(f"[simple_rl] collect process {spec.proc}: idle after generation {mine.generation}, the {plays}. that it has played: {word}", flush=True)
