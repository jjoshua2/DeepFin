"""One admitted, supervised GPU job of a run that is described by a table: the identity collect or one generation of one line.

Started only by scripts/run_control.py. VN's child (scripts/rl_vn_phase.py) with the checks and the audit of the run's table: each
invocation passes a fresh full GPU gate before torch is imported, and a generation whose own settings, collect or train check
rejects its output writes ``invalid.json`` and exits 12. In a run whose table has a ``block``, the block's conductor
(scripts/rl_run_block.py) starts the generations for the supervisor, and they inherit its pass.

As VP's child it may start beside foreign GPU processes while the owner allows it (``OK shared``, chess_anti_engine/utils/gpu_gate.py),
and with ``--own-gpu`` it does not ask to. The memory it asks for is the start record's. The ``RUN_GPU`` line says what the gate saw.

With ``block.players_ahead`` the conductor starts it while the generation before it still learns (``goes_ahead``). Then it passes the gate, loads the
processes of its collect and waits. Its turn comes when that generation is sealed and checked: from there on it is the job that it would be if it
started then, with the same checks in the same order, and its collect hands the net to processes that have loaded in place of starting them.

With ``block.older_net`` their net is there already, and they do not wait: they play before the turn (``_plays_early``). At the turn the job draws everything
anew from the sealed files and goes on with them if it is the same; else it puts their play aside, says so in its log and plays the generation itself.
"""
from __future__ import annotations

import contextlib
import functools
import importlib
import json
import os
import socket
import sys
from collections.abc import Generator
from multiprocessing.connection import wait
from pathlib import Path
from typing import TYPE_CHECKING, Any

if __name__ in ("__main__", "__mp_main__"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_anti_engine.simple_rl.phase_stamps import QUOTED
from chess_anti_engine.utils.gpu_gate import (
    ENV_ALLOW,
    ENV_PASSED,
    ENV_TEST,
    require_gpu_idle,
)
from scripts import rl_vn_phase, run_block, run_checks
from scripts.tied_phase_checks import require
from scripts.tied_prepare import read, sha

if TYPE_CHECKING:
    from chess_anti_engine.simple_rl.players_ahead import Crew, Part


def gate(run: Path, share: bool = True, identity: bool = False) -> None:
    """VP's admission under this tool's name and markers. ``share``: False asks for the card alone. ``identity``: for the identity collect,
    which may need more memory than the run's own generations. A generation inside a block (scripts/run_block.py) inherits the pass of its
    parent, the block's conductor, which has written what was seen of the card."""
    require("torch" not in sys.modules, "torch already imported")
    start, passed = read(run / "start.json"), os.environ.get(ENV_PASSED)
    inside = "block" in start and passed is not None and not identity
    require(not {ENV_ALLOW, ENV_TEST}.intersection(os.environ) and (passed is None or inside), "fresh GPU check required")
    need = start["shared_need_mib"] if share else None
    if need is not None and identity:
        need = max(need, run_checks.IDENTITY_NEED_MIB)
    try:
        result = require_gpu_idle("rl_run_phase", device="cuda", shared_need_mib=need)
    except SystemExit as exc:
        if exc.code == 8:
            print("RUN_GATE_REFUSED", flush=True)
        raise
    if passed is not None:
        require(result.status == "OK inherited" and passed.split(":")[:2] == [str(os.getppid()), run_block.TOOL], "not the pass of the block's conductor")
    else:
        require(result.status in run_checks.Checks.GATE_PASSES, "fresh GPU admission required")
        print("RUN_GPU " + json.dumps({"status": result.status, **result.readings}, sort_keys=True), flush=True)
    print("RUN_ADMITTED", flush=True)


def _hears(link: socket.socket, crew: Crew | None = None) -> dict[str, Any]:
    """The conductor's next word: ``begin``, when the trainer beside these players has made its first update, or ``log``, at the job's turn. The end of the link is the end
    of the job. So is the loss of a process of ``crew`` that plays already: its conductor sees that, and starts the job in its turn."""
    said = b""
    while not said.endswith(b"\n"):
        while crew is not None:
            at_play = crew.at_play()  # before the look: one that is lost in between has its end in it
            if (why := crew.lost()) is not None:
                raise SystemExit(why)
            if link in wait([link, *at_play]):
                break
        more = link.recv(1)  # the next word may be there already, and it is not this one's
        if not more:
            raise SystemExit("the conductor has ended the block")
        said += more
    return json.loads(said)


def its_turn(link: socket.socket, crew: Crew | None = None) -> str:
    """The log in which a job that was started ahead goes on, when its conductor says so. The conductor says ``begin`` to every job, also to one that has no players who
    could: it cannot know, and that is not the turn."""
    while (log := _hears(link, crew).get("log")) is None:
        pass
    return log


def _part(phase: Any, folder: Path, g: int, settings: Any, net: Path) -> Part:
    """What the players of generation ``g`` play: as rl_vn_phase.produce asks for it."""
    from chess_anti_engine.simple_rl.players_ahead import Part

    return Part.drawn(gen_dir=folder / "collect", generation=g, checkpoint=net, train_jsonl=Path(phase.start["train_jsonl"]), settings=settings,
                      pause_markers=(Path(phase.start["pause"]),))


def _plays_early(before: Any, crew: Crew, g: int, settings: Any, net: Path) -> None:
    """The players begin with generation ``g``, before its job's turn. ``before``: the generation before it, whose collect is sealed. Nothing is checked or
    sealed here: all that comes of it is worth nothing until ``_goes_on_with`` has compared it at the turn."""
    folder = before.loop / f"gen_{g:04d}"
    run_block.begins_early(folder)
    crew.begins(_part(before, folder, g, settings, net))


def _goes_on_with(phase: Any, crew: Crew) -> str | None:
    """At the job's turn: why it does not go on with what its players have begun, or None. The generation before is sealed now, and ``phase`` reads from it what a job
    that starts now would read."""
    from chess_anti_engine.simple_rl.collect import CollectSettings

    due = _part(phase, phase.d, phase.g, CollectSettings(**phase.collect), Path(phase.actor()["path"]))
    return crew.lost() or crew.other(due.plan, due.starts, due.specs)


class _Words:
    """What a job and its players write into the conductor's file before the job's turn, and the players that play already until their end. It goes into the job's log;
    the conductor hears how far, and brings the rest if the job cannot (rl_run_block.Ahead.rest). Made just before the players begin: what is there by then
    belongs to the log in any case, and what they say from there on only if the job goes on with them. Else it is quoted, so that nobody takes their moves for the job's."""

    def __init__(self, link: socket.socket) -> None:
        sys.stdout.flush()
        sys.stderr.flush()
        self.link, self.file, self.at = link, os.dup(1), 0
        self.before = os.fstat(self.file).st_size

    def begins_the_log(self) -> None:
        """What was said before the players began."""
        os.write(1, os.pread(self.file, self.before, 0))
        self._came_to(self.before)

    def passes_on(self, whole: bool = True) -> None:
        """What they have said since then. ``whole``: also a last line that has no end yet. Its writers have ended then."""
        while more := os.pread(self.file, 1 << 20, self.at):
            if not whole and not (more := more[:more.rfind(b"\n") + 1]):
                break
            os.write(1, more)
            self._came_to(self.at + len(more))

    def quotes(self) -> None:
        """The same, of players that have ended and that the job does not go on with."""
        end = os.fstat(self.file).st_size
        said = os.pread(self.file, end - self.at, self.at)
        os.write(1, b"".join(QUOTED.encode() + x + b"\n" for x in said.splitlines()))
        self._came_to(end)

    def _came_to(self, at: int) -> None:
        self.at = at
        with contextlib.suppress(OSError):
            self.link.sendall(json.dumps({"passed": self.at}).encode() + b"\n")


@contextlib.contextmanager
def goes_ahead(run: Path, checks: run_checks.Checks, fd: int) -> Generator[Crew | None]:
    """The part of a job before its turn, when it was started ahead; ``fd``: its link to the conductor. It gives the processes of the job's collect, which have
    loaded, or None, and the log says why.

    It reads nothing of the generation before its own but the sealed collect, whose settings, positions and net the processes load with. None of the job's
    checks is made here, and none is left out later. With an older net it also draws the openings of its own generation from that collect, and the processes load
    with the net that they play."""
    from chess_anti_engine.stockfish.uci import _child_reap_guard

    _child_reap_guard(int(os.environ[ENV_PASSED].partition(":")[0]))  # whatever ends the conductor ends this process
    link = socket.socket(fileno=fd)
    link.set_inheritable(False)
    said = {k: sys.argv[sys.argv.index(k) + 1] for k in ("--start-sha", "--line", "--generation")}
    start, g = read(run / "start.json"), int(said["--generation"])
    require(sha(run / "start.json") == said["--start-sha"] and "players_ahead" in start, "this run lets no players load ahead")
    gate(run, "--own-gpu" not in sys.argv)
    from chess_anti_engine.simple_rl import compiled_forward
    from chess_anti_engine.simple_rl.collect import CollectSettings
    from chess_anti_engine.simple_rl.players_ahead import Crew, writes_to

    before, early = checks.phase(run, said["--line"], g - 1), run_block.older_net(start)
    settings, crew, why = CollectSettings(**before.collect), None, None
    net = Path(run_checks.player_net(start, before.loop, said["--line"], g)["path"]) if early else before.prev / "train/model_avg.pt"
    if settings.forward_form != compiled_forward.MODULE:  # its programs' folder is emptied only by a collect of which nobody has loaded them
        why = compiled_forward.why_fill(before.loop / compiled_forward.CACHE)
    if why is None:
        crew = Crew.of(before.d / "collect", before.g, net, settings)
    with crew or contextlib.nullcontext():
        for name in ("learn", "read_ahead"):  # what the job itself will need
            importlib.import_module(f"chess_anti_engine.simple_rl.{name}")
        words = log = late = None
        if early and crew is not None and crew.lost() is None:
            if run_block.trainer_first(start):
                log = _hears(link).get("log")
                if log is not None:
                    late = "its turn came before the first update of the trainer beside it was heard of"  # these players have loaded, and play with their job
            if log is None and crew.lost() is None:
                words = _Words(link)
                _plays_early(before, crew, g, settings, net)
        log = log or its_turn(link, None if words is None else crew)
        if crew is not None and words is not None:
            writes_to(log)
            words.begins_the_log()
            phase, more = checks.phase(run, said["--line"], g), {}
            if (why := _goes_on_with(phase, crew)) is not None:
                crew.end()
                crew, more = None, {"thrown_away": run_block.puts_away(run, phase.d, log)}
                words.quotes()
            else:
                words.passes_on(whole=False)
                crew.passes_on = words.passes_on
            print(f"RUN_AHEAD {json.dumps({'why': why, **more} if crew is None else crew.says(log), sort_keys=True)}", flush=True)
            if crew is not None:
                (phase.d / run_block.EARLY).unlink()  # from here on it is the folder of a job at its turn
            yield crew
            return
        if crew is None:
            why = f"the compiled programs are due to be made anew: {why}"
        elif (why := crew.lost()) is not None:
            crew.end()
            crew = None
        sys.stdout.flush()
        said = os.pread(1, 1 << 20, 0)  # what it and its players said before its turn, in the conductor's file
        writes_to(log)
        has = {"why": why} if crew is None else {**crew.says(log), **({} if late is None else {run_block.NOT_EARLY: late})}
        os.write(1, said + f"RUN_AHEAD {json.dumps(has, sort_keys=True)}\n".encode())  # all or none
        yield crew


def main() -> int:
    require("--run" in sys.argv[:-1], "no --run")
    run = Path(sys.argv[sys.argv.index("--run") + 1])
    checks, fd = run_checks.of_run(run), os.environ.pop(run_block.LINK, None)
    if fd is not None:
        with goes_ahead(run, checks, int(fd)) as crew:
            return rl_vn_phase.main(checks, checks.phase, lambda share=True: None, __doc__, exit_after_receipt=True, crew=crew)
    admit = functools.partial(gate, run, **({"identity": True} if "identity" in sys.argv[1:] else {}))
    return rl_vn_phase.main(checks, checks.phase, admit, __doc__, exit_after_receipt=True)


if __name__ == "__main__":
    sys.exit(main())
