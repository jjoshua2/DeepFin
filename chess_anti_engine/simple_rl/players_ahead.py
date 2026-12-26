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
Until then nothing is sealed, and what such a crew has played is worth nothing without a collect that takes it."""
from __future__ import annotations

import contextlib
import importlib
import multiprocessing
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from multiprocessing import util
from multiprocessing.connection import Connection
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


def loaded_by(spec: ProcSpec) -> list[Any]:
    return [getattr(spec, k) for k in SAME]


@dataclass(frozen=True)
class Loaded:
    """What a process has when it gets its spec: the evaluator whose programs run (None: the net is loaded when it comes), and what
    its record says of it."""

    evaluator: Any
    record: dict[str, Any]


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


class Crew:
    """The processes of a later collect. Use it as a context manager: then none of them outlives its use."""

    def __init__(self, specs: Sequence[ProcSpec]) -> None:
        """``specs``: those of the collect that was sealed last (``of``), one for each process."""
        if not specs or any(s.settings.collect_evaluator != "per-process" or s.settings.sf_opponent_one_in for s in specs):
            raise ValueError("processes can load ahead when each has a network of its own and plays its whole share at once")
        ctx = multiprocessing.get_context("spawn")  # as collect._run_procs
        self.specs, self.children, self.links = list(specs), [], []
        self.reports: list[dict[str, Any]] = []  # of the processes that have loaded, in their order
        self.checkpoint_sha256 = ""  # of the net that they will play
        self.output: str | None = None  # where the processes write from their spec on; None: where they do
        self.part: Part | None = None  # what they play already
        self.began = 0.0  # when they got it (time.perf_counter)
        self.played_seconds: float | None = None  # how long they had played by then when their collect was asked for
        self.passes_on: Callable[[], None] | None = None  # called when they have ended: their words, which went elsewhere, into the caller's log
        util.Finalize(self, _close, (self.links,), exitpriority=0)  # before an exit joins its children: one that still waits would hold it up for ever
        try:
            for s in self.specs:
                ours, theirs = ctx.Pipe()
                self.links.append(ours)
                with theirs:
                    child = ctx.Process(target=_main, args=(s, theirs, time.monotonic()), name=f"simple_rl_collect_{s.proc:02d}")
                    child.start()
                    self.children.append(child)
        except BaseException:
            self.end()
            raise

    @classmethod
    def of(cls, gen_dir: Path, generation: int, checkpoint: Path, settings: CollectSettings) -> Crew:
        """The processes of the sealed collect in ``gen_dir``, which played ``checkpoint``, as they were at its start."""
        lines = [{"line": x} for x in (gen_dir / "starts.txt").read_text().splitlines()]
        return cls(collect.proc_specs(settings, gen_dir=gen_dir, generation=generation, checkpoint=checkpoint, openings=lines))

    def lost(self) -> str | None:
        """Waits until every process has loaded or one is lost. Which one, or None. Nothing depends on a crew that has lost one: end it, and the collect
        starts its own processes."""
        for ours, child, spec in list(zip(self.links, self.children, self.specs, strict=True))[len(self.reports):]:
            try:
                self.reports.append(ours.recv())
            except (EOFError, OSError):
                child.join(5)
                return f"collect process {spec.proc} ended while it loaded (exit code {child.exitcode})"
        well = (None,) if self.part is None else (None, 0)  # one that has played its part has ended
        gone = [(spec.proc, child.exitcode) for child, spec in zip(self.children, self.specs, strict=True) if child.exitcode not in well]
        return f"collect process(es) ended while they {'waited' if self.part is None else 'played'} (process, exit code): {gone}" if gone else None

    def begins(self, part: Part) -> None:
        """They play ``part``, before their collect is asked for. Its folder must not be there: what is found in it later was played by them."""
        self.fits(part.specs, part.plan["checkpoint_sha256"])
        gen_dir = Path(part.specs[0].gen_dir)
        gen_dir.mkdir()
        write_json_atomic(gen_dir / collect.PLAN, part.plan)
        Path(part.specs[0].starts_path).write_text(part.starts)
        self.plays(part.specs)
        self.part, self.began = part, time.perf_counter()

    def at_play(self) -> list[int]:
        """What becomes readable when one of the processes that still run ends (multiprocessing.connection.wait)."""
        return [c.sentinel for c in self.children if c.exitcode is None]

    def other(self, plan: dict[str, Any], starts: str, specs: list[ProcSpec]) -> str | None:
        """Why what they play is not this, a ``Part``'s three, or None."""
        if self.part is None:
            return "they play nothing"
        differs = self.part.other(Part(plan, starts, specs))
        return f"it was played by another plan than the one at its turn, which differs in {', '.join(differs)}" if differs else None

    def says(self, output: str) -> dict[str, Any]:
        """What the caller's log says of a crew that has loaded. From their specs on the processes write to the end of ``output`` too, but not those that
        play already (``passes_on``)."""
        self.output = output
        out: dict[str, Any] = {"players": len(self.children), "loading_seconds": max(r["loading_seconds"] for r in self.reports)}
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
        for ours, spec in zip(self.links, specs, strict=True):
            with ours, contextlib.suppress(OSError):
                ours.send((spec, self.checkpoint_sha256, self.output))

    def end(self) -> None:
        """No process of the crew is left after this."""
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


def _main(spec: ProcSpec, link: Connection, begun: float) -> None:
    """Entry point of a process that loads ahead."""
    collect._enter_proc(spec)
    evaluator = _loads(spec)
    loaded = time.monotonic()
    record = {"net_sha256": sha256_file(Path(spec.checkpoint)), "loading_seconds": round(loaded - begun, 3)}
    sys.stdout.flush()  # whoever reads that it has loaded finds its words
    try:
        link.send(record)
        mine, sha256, output = link.recv()
    except (EOFError, OSError):
        exit_after_durable_outputs(1)  # nobody is there any more to play for; and whoever is all the same must not take it for one that has played
    link.close()
    if output is not None:
        writes_to(output)
    if loaded_by(mine) != loaded_by(spec):
        raise RuntimeError(f"collect process {spec.proc} has loaded for other settings than those it is to play with")
    own = sha256_file(Path(mine.checkpoint))  # its own reading: the one that its rows name (replay/shard.py's model_sha256)
    if own != sha256:
        raise RuntimeError(f"{mine.checkpoint} is not the net that collect process {spec.proc} was told to play")
    record["waited_seconds"] = round(time.monotonic() - loaded, 3)
    collect._play_proc(mine, checkpoint_sha256=own, ahead=Loaded(evaluator, record))
    exit_after_durable_outputs(0)  # as collect._proc_main
