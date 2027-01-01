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

With ``block.stays`` it is the job of every generation of its block (``stays``): the conductor gives it one turn after the other, and its players and what its trainer
holds of the card's memory stay. Each generation is made by the same checks in the same order, from the sealed files, by a trainer of its own.
"""
from __future__ import annotations

import contextlib
import functools
import gc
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


def gate(run: Path, share: bool = True, identity: bool = False, again: bool = False) -> None:
    """VP's admission under this tool's name and markers. ``share``: False asks for the card alone. ``identity``: for the identity collect,
    which may need more memory than the run's own generations. A generation inside a block (scripts/run_block.py) inherits the pass of its
    parent, the block's conductor, which has written what was seen of the card. ``again``: the same process does so for a further generation, and has loaded torch since."""
    start, passed = read(run / "start.json"), os.environ.get(ENV_PASSED)
    inside = "block" in start and passed is not None and not identity
    require("torch" not in sys.modules or (again and inside and run_block.players_stay(start)), "torch already imported")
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


def _plays_early(before: Any, crew: Crew, g: int, settings: Any, net: Path, words: str | None = None) -> None:
    """The players begin with generation ``g``, before its job's turn. ``before``: the generation before it, whose collect is sealed. ``words``: where they write from now on, if
    not where they do. Nothing is checked or sealed here: all that comes of it is worth nothing until ``_goes_on_with`` has compared it at the turn."""
    folder = before.loop / f"gen_{g:04d}"
    run_block.begins_early(folder)
    crew.begins(_part(before, folder, g, settings, net), words)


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

    def __init__(self, link: socket.socket, path: str | None = None) -> None:
        """``path``: of a job that stays, the file for its next generation, in which nothing stands yet."""
        sys.stdout.flush()
        sys.stderr.flush()
        self.link, self.file, self.at = link, os.dup(1) if path is None else os.open(path, os.O_RDONLY), 0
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


class Block:
    """What a job that stays keeps from one generation of its block to the next, and what it does between them. rl_vn_phase.produce calls ``sealed``, and the trainer calls
    ``holds.takes`` at its first update."""

    def __init__(self, link: socket.socket, order: str, rest_s: int = 0, trainer_later_s: int = 0) -> None:
        from chess_anti_engine.simple_rl.card_rest import CardRest
        from chess_anti_engine.simple_rl.held_memory import HeldMemory

        begins = self._begins

        class Holds(HeldMemory):
            def takes(self) -> None:
                super().takes()
                begins()

        self.link, self.at_seal = link, order == "at_seal"
        self.holds = Holds()
        self.rest = CardRest(rest_s, trainer_later_s) if rest_s else None
        self.crew: Crew | None = None
        self.next: dict[str, Any] | None = None  # the generation that the players begin with before its turn
        self.words: _Words | None = None  # what they say of it until then
        self.ends: str | None = None  # why the job ends after this generation, though its block does not
        self.phase: Any = None  # the generation that has its turn, once its collect is sealed; None: its players have no leave to go on
        self.held: dict[int, dict[str, Any]] = {}  # {how many generations were made: what the players and the trainer held after that}

    def sealed(self, phase: Any) -> None:
        """The collect of ``phase`` is sealed, and its players are idle. They end here if nothing is left for them."""
        crew = self.crew
        if crew is None or self.next is None:
            if crew is not None:
                crew.end()
            return
        now = self.held.setdefault(crew.turn, {})
        now |= {str(p): x for p, x in crew.idle.items()}
        self.ends = crew.unfit() or run_block.grown(self.held.get(2, {}), {**now, **{k: x for k, x in self.held.get(crew.turn - 1, {}).items() if k == "trainer"}})
        if self.ends is not None:
            crew.end()
            return
        self.phase = phase
        if self.rest is None:
            self._begins_at_once()

    def rests(self, phase: Any) -> None:
        """The rows of this learn step are ready, and its trainer is not made yet: the card rests. Players who would begin at the seal begin after that, and the trainer with them or later."""
        assert self.rest is not None
        self.rest.waits(phase.last_work(), self._begins_at_once)

    def _begins_at_once(self) -> bool:
        """Whether the players have been given the next generation here."""
        if self.at_seal and self.holds.taken is not None:  # the first trainer has nothing yet, and would ask for all of it beside them
            self._begins()
        return self.words is not None

    def _begins(self) -> None:
        """The players begin with the next generation, unless they have, or the conductor forbids it."""
        phase, crew, self.phase = self.phase, self.crew, None
        if phase is None or crew is None or self.next is None:
            return
        if (why := crew.unfit()) is None:
            self.link.sendall(json.dumps({"asks": self.next["label"]}).encode() + b"\n")
            why = _hears(self.link)["why"]
        if why is None:
            from chess_anti_engine.simple_rl.collect import CollectSettings

            try:
                net = Path(run_checks.player_net(phase.start, phase.loop, phase.line, phase.g + 1)["path"])
                _plays_early(phase, crew, phase.g + 1, CollectSettings(**phase.collect), net, self.next["words"])
            except (OSError, RuntimeError, ValueError) as exc:  # lost since that look, or a file that could not be made or read: the trainer goes on
                why = str(exc)
        if why is not None:
            self.ends = why
            crew.end()
            return
        self.words = _Words(self.link, self.next["words"])

    def made(self) -> None:
        """The generation has its receipt."""
        from chess_anti_engine.simple_rl.players_ahead import holds

        gc.collect()
        trainer = holds()
        if self.crew is not None:
            self.held.setdefault(self.crew.turn - (self.words is not None), {})["trainer"] = trainer
            self.ends = self.ends or (self.crew.lost() if self.next is not None else None)
        print(f"RUN_HELD {json.dumps(trainer, sort_keys=True)}", flush=True)


def _helper_keeps_no_log() -> None:
    """multiprocessing's own helper process begins with the first players and lives as long as this one. It would write its last words into the log that was open then, the first
    generation's, which is final long before."""
    from multiprocessing import resource_tracker

    from chess_anti_engine.simple_rl.players_ahead import writes_to

    mine = os.dup(1), os.dup(2)
    writes_to(os.devnull)
    resource_tracker.ensure_running()
    for fd, own in enumerate(mine, 1):
        os.dup2(own, fd)
        os.close(own)


def _becomes(argv: list[str], g: int) -> str | None:
    """This process is the job of this command from here on: its checks compare that with what the supervisor has asked for (vn_control.require_parent). Why it cannot be, or
    None: another command than its own but for the generation, which must be ``g``."""
    at = sys.orig_argv.index("--generation") + 1
    if argv != [*sys.orig_argv[:at], str(g), *sys.orig_argv[at + 1:]]:
        return "the job that stays was asked for another command than its own with the next generation"
    sys.argv = argv[len(argv) - len(sys.argv):]
    sys.orig_argv = argv
    return None


def stays(run: Path, checks: run_checks.Checks, fd: int) -> int:
    """The job of a block with ``block.stays``; ``fd``: its link to the conductor (rl_run_block.Staying). It makes one generation after the other as ``rl_vn_phase.main`` does for one."""
    from chess_anti_engine.simple_rl.common import exit_after_durable_outputs
    from chess_anti_engine.stockfish.uci import _child_reap_guard

    _child_reap_guard(int(os.environ[ENV_PASSED].partition(":")[0]))  # whatever ends the conductor ends this process
    link = socket.socket(fileno=fd)
    link.set_inheritable(False)
    said = {k: sys.argv[sys.argv.index(k) + 1] for k in ("--start-sha", "--line", "--generation")}
    start, line, g = read(run / "start.json"), said["--line"], int(said["--generation"])
    order = run_block.stays(start)
    if order is None or sha(run / "start.json") != said["--start-sha"]:
        raise ValueError("this run lets no job stay")
    turn = _hears(link)
    gate(run, "--own-gpu" not in sys.argv)
    from chess_anti_engine.simple_rl import compiled_forward
    from chess_anti_engine.simple_rl.collect import CollectSettings
    from chess_anti_engine.simple_rl.players_ahead import Crew, writes_to

    phase, block, why = checks.phase(run, line, g), Block(link, order, run_block.rest_s(start), run_block.trainer_later_s(start)), None
    settings = CollectSettings(**phase.collect)
    if settings.forward_form != compiled_forward.MODULE:  # as in ``goes_ahead``
        why = compiled_forward.why_fill(phase.loop / compiled_forward.CACHE)
    if why is not None:
        why = f"the compiled programs are due to be made anew: {why}"
    else:
        _helper_keeps_no_log()
        block.crew = Crew.of(phase.prev / "collect", g - 1, Path(phase.actor()["path"]), settings, stays=True)
    with block.crew or contextlib.nullcontext():
        if block.crew is not None and (why := block.crew.lost()) is not None:
            block.crew.end()
            block.crew = None
        if block.crew is None:  # this generation is played by processes that start for it, and the next block tries again
            block.ends, says = f"no players that stay: {why}", {"no_players": why}
        else:
            link.sendall(json.dumps({"players": [c.pid for c in block.crew.children]}).encode() + b"\n")
            says = block.crew.says(turn["log"])
        print(f"RUN_AHEAD {json.dumps({**turn['begins'], **says}, sort_keys=True)}", flush=True)
        while True:
            block.next = turn["next"] if block.crew is not None else None
            rl_vn_phase.main(checks, checks.phase, lambda share=True: None, __doc__, crew=block.crew, block=block)  # it has passed the gate
            block.made()
            if block.next is None or block.ends is not None:
                if turn["next"] is not None:
                    link.sendall(json.dumps({"ends": block.ends}).encode() + b"\n")
                if block.crew is not None:
                    block.crew.end()
                exit_after_durable_outputs(0)
            # Between two generations: the log of the one that is made is final when the conductor hears of it.
            log, after, words, crew = turn["log"], block.next, block.words, block.crew
            assert crew is not None
            assert words is not None
            writes_to(after["words"])
            link.sendall(json.dumps({"made": log}).encode() + b"\n")
            try:
                while "turn" not in _hears(link, crew):
                    pass
            except SystemExit as exc:  # a player is lost, or the conductor
                with contextlib.suppress(OSError):
                    link.sendall(json.dumps({"ends": str(exc)}).encode() + b"\n")
                raise
            g += 1
            why = _becomes(after["argv"], g) or _goes_on_with(checks.phase(run, line, g), crew)
            link.sendall(json.dumps({"fits": why}).encode() + b"\n")
            if why is not None:
                raise SystemExit(why)
            turn = _hears(link)
            writes_to(turn["log"])
            gate(run, "--own-gpu" not in sys.argv, again=True)  # before the players' moves: a log with moves and without this is a loss that no resume takes
            words.passes_on(whole=False)
            crew.passes_on, block.words = words.passes_on, None
            print(f"RUN_AHEAD {json.dumps(crew.says(turn['log']), sort_keys=True)}", flush=True)
            (run / line / f"loop/gen_{g:04d}" / run_block.EARLY).unlink()  # from here on it is the folder of a job at its turn


def _admits_the_identity(run: Path, share: bool = True) -> None:
    from scripts import run_identity

    gate(run, share, identity=True)
    run_identity.says(run)


def main() -> int:
    require("--run" in sys.argv[:-1], "no --run")
    run = Path(sys.argv[sys.argv.index("--run") + 1])
    checks, fd = run_checks.of_run(run), os.environ.pop(run_block.LINK, None)
    if (kept := os.environ.pop(run_block.STAYING, None)) is not None:
        return stays(run, checks, int(kept))
    if fd is not None:
        with goes_ahead(run, checks, int(fd)) as crew:
            return rl_vn_phase.main(checks, checks.phase, lambda share=True: None, __doc__, exit_after_receipt=True, crew=crew)
    admit = functools.partial(_admits_the_identity, run) if "identity" in sys.argv[1:] else functools.partial(gate, run)
    return rl_vn_phase.main(checks, checks.phase, admit, __doc__, exit_after_receipt=True)


if __name__ == "__main__":
    sys.exit(main())
