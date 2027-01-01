"""A block: several generations of a line under one pass of the GPU gate.

Without it every generation's job passes the gate for itself, which takes some five seconds with nothing on the card. In a run whose
table has a ``block`` (scripts/run_table.py) the supervisor starts one program more, the conductor (scripts/rl_run_block.py). It passes
the gate, holds the GPU device open and no memory on it, and starts the generations' jobs one after the other, whenever the supervisor
asks for the next. They are the jobs that the supervisor starts without it: the same command, environment, folder and log, a request, a
record, a seal and a receipt for each generation, checked before the next one starts. All that is new for a job is its parent, and that
it inherits the gate's pass.

What holds:

  - One conductor makes at most ``block.generations``. A block also ends when a job did not end with 0 or left a process behind, when
    the run waits (its HOLD), pauses or ends, when the gate passed beside a foreign job, and when the card is no longer the block's own
    (gpu_gate.still_alone, looked at before every further job). The next generation then begins a new block, and that asks the gate.
  - All processes of a block are one process group, the conductor's, so a stop reaches every one of them.
  - A conductor that loses its supervisor starts nothing more. The job that runs ends at its next look at its parents, as without a block.
  - The log of every generation says which block it was made in, as which one, by which process, and what was seen of the card
    (``RUN_BLOCK``, ``RUN_GPU``). The supervisor checks at every record, and again in a recount, that a generation begins a block with a
    full pass of its own or follows on the one before it.

With ``block.players_ahead`` the conductor starts the next generation's job as soon as the collect of the one that runs is sealed, while that one
learns. This job loads the processes of its collect (chess_anti_engine/simple_rl/players_ahead.py) and waits. All else is as above: the supervisor asks for it in
its turn, when the generation before it is sealed and checked, and then its conductor lets it go on, in its log and with its checks, and gives its players their
net. So the order of the work, and with it every bit, is the same.

  - What the players hold on the card beside the learn step is reckoned at the claim, which refuses what does not fit, and looked at before the start.
  - It ends with the block, whatever ends that, and when a HOLD lies beside the run none is started. A generation whose job was not started ahead, or was lost
    while it waited, is started in its turn like any other.
  - The log of every generation says how many of its players had loaded ahead, or why none had (``RUN_AHEAD``), and the supervisor compares it with the sealed collect.

With ``block.older_net`` too, which changes the recipe, generation g is played by the net of g - 2 (``run_checks.net_of``) and not by that of g - 1. That net is sealed and
checked before the job of g - 1 begins. So the players that have loaded ahead do not wait: they play, before their job's turn, beside the learn step of g - 1.

  - Nothing is sealed before the turn. Until then a job has written nothing but ``early.json`` and what its players play, in the generation's own folder.
  - At its turn it draws everything anew from the sealed files. Only if that is what its players were given does it go on with them.
  - Early play that is not gone on with is never continued and never counted: whatever ended it, its folder is moved aside whole, after the processes that wrote there have
    ended, and the generation is played from its start, by the same net. That is so also when it begins a block, after a stop and at the beginning of a link.
  - A HOLD ends it, so that the card is free as soon as the generation that learns has come to its end.
  - With ``block.trainer_first`` too, which changes no bit, they begin only when the learn step of g - 1 has made its first update. Then the trainer has its context and its
    memory on the card, and the net that its snapshot is compared with. On 2026-12-26 trainers that were made beside players at work got theirs only when those had ended.
  - With ``block.trainer_holds`` too, which changes no bit either, that trainer first takes the memory that the rest of its learn step will ask for
    (chess_anti_engine/simple_rl/held_memory.py). It is charged at the claim, and every generation's record must show that it was taken. How often the trainer asked for
    more after that stands in the generation's ``health`` line: 0 is what the key is for.
  - While they play nobody of the run asks nvidia-smi: not the conductor at the turn, and not the collect that goes on with them. The card may answer only when they have ended.
  - What was thrown away stands in the logs and in the end record (``thrown_away``). It is in no job's time: it ran beside the job of the generation before.

With ``block.stays``, which changes no bit either, the block is one job: a process that is the trainer of all its generations and keeps their players
(chess_anti_engine/simple_rl/players_ahead.py). For the supervisor nothing changes. Each generation has its request, its log, its record, its seal and its receipt,
and is checked before the next one gets its turn. The conductor (``rl_run_block.Staying``) hands the job one turn after the other, and the job takes the command line
that comes with it for its own: from then on its checks compare that one with the supervisor's request.

  - ``at_seal``: the next generation's play begins as soon as the collect is sealed and its players are idle. In the first learn step of a block nobody has the trainer's memory
    yet, so there it begins after the first update, as in ``trainer_first``. ``after_first_update``: so in every generation.
  - With ``block.rest_s`` too, which changes no bit either, the card rests for so many seconds after the last work of each generation
    (chess_anti_engine/simple_rl/card_rest.py). The job reads the rows of its learn step meanwhile. Then the players begin, where they would have begun at the seal, and the trainer
    is made. With ``block.trainer_later_s`` it is made so many seconds later than that, as it is without a rest, where it reads its rows beside them. Every generation's record must show the
    whole rest, before its own trainer and before the players of the next one.
  - The players end with the last collect of the block or of the run, before its learn step. They end too, and the block ends with the generation that learns, when a HOLD lies beside
    the run, when the machine has less memory free than the supervisor wants for a job, when one of them is lost or late, when they or the trainer have grown beyond a limit (``grown``),
    and when the trainer is not done ``TRAINER_LATE_S`` after the last record of their play. The next generation then begins a block with new players, and its ``RUN_AHEAD`` line and
    the end record say why (``cut``, ``cut_short``).

Here is the supervisor's side of it. No torch.
"""

from __future__ import annotations

import contextlib
import json
import os
import select
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

from chess_anti_engine.utils.child_group import stop_child_group
from scripts import tied_control as tc
from scripts.tied_prepare import check, read, write

PROGRAM = Path(__file__).resolve().parent / "rl_run_block.py"
TOOL = "rl_run_block"
INHERITED = ("OK inherited",)  # the gate's word for a job inside a block
ANSWER_S = 120  # the conductor's look at the card takes a second, and at most four of nvidia-smi's own limits
LINK = "RUN_STARTED_AHEAD"  # in the environment of a job that was started ahead of its turn: the descriptor of its link to the conductor
STAYING = "RUN_STAYS"  # the same of a job that stays for its whole block
STAYS = ("at_seal", "after_first_update")  # when its players begin with the next generation
EARLY = "early.json"  # in a generation's folder as long as all that is there was played before its job's turn
PUT_AWAY = "early"  # the folder in the run that takes early play that was not gone on with
REST_MOST_S = 60  # ``rest_s``, and ``trainer_later_s``
REST_CLOCK_S = 1.0  # so much shorter than asked a rest may look to the audit: several processes read the clock for it, and the system may set that
SILENT_S, LOADING_S = 120, 300  # ``silent``: a player at play, and one that has not begun
TRAINER_LATE_S = 60.0  # so long after the last record of a play the players of a job that stays rest beside a trainer that is not done
# By so much more memory than after the block's second generation one player, all of them, or the trainer may hold, of the machine's and of the card's.
# To be confirmed by card test 2 (docs/experiments/2026-12-28-job-stays.md).
PLAYER_MORE_MIB, PLAYERS_MORE_MIB, TRAINER_MORE_MIB = 1024, 2048, 2048
LIMIT = "a memory limit"  # so begins the reason of a block that ended for that
# So long the processes of a block may take to be gone after the hard kill. One that stands in a request to the graphics driver ends only when that is answered: after up to 203 s
# (WSL, 2026-12-26), and in card test 2 (2026-12-28) 48 s after the kill, beside a query of somebody else's.
ENDING_S, SLOW_END_S = 240.0, 15.0


# ── The processes ──────────────────────────────────────────────────────────


class Words:
    """What comes over a socket: JSON, one word a line."""

    def __init__(self, link: socket.socket) -> None:
        self.link, self.heard, self.over = link, b"", False  # ``over``: the other end is closed

    def next(self, wait: float = 0) -> dict | None:
        """None: there is none within ``wait`` seconds, or the other end is closed."""
        while b"\n" not in self.heard and not self.over and select.select([self.link], [], [], wait)[0]:
            try:
                more = self.link.recv(4096)
            except ConnectionResetError:
                more = b""
            self.over = not more
            self.heard += more
        word, end, rest = self.heard.partition(b"\n")
        if not end:
            return None
        self.heard = rest
        return json.loads(word)


def argv(start: dict, start_sha: str, alone: bool) -> list[str]:
    """The conductor's command. ``alone``: it asks the gate for the card alone, as a job with ``--own-gpu`` does."""
    return [start["gpu_python"], "-IBu", str(PROGRAM), "--run", start["run"], "--start-sha", start_sha, *(["--own-gpu"] if alone else [])]


def starter(start: dict, start_sha: str, pid: int) -> int:
    """The parent of process ``pid``, which must be the conductor of a block of this run."""
    said = Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    check(said in [argv(start, start_sha, alone) for alone in (False, True)], "not started by the conductor of a block")
    return int(Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[1])


def ends(conductor: Any) -> None:
    """``stop_child_group`` for a block's conductor, or a job of it, and all that it leads: with the time that the driver may take, and a word when it took long."""
    began = time.monotonic()
    stop_child_group(conductor, kill_wait=ENDING_S)
    if (took := time.monotonic() - began) >= SLOW_END_S:
        print(f"it took {took:.0f} s until all processes of the block had ended", flush=True)


class Block:
    """One conductor, and the socket on which it is asked for jobs. ``popen``: what starts it, all but its input."""

    def __init__(self, command: list[str], **popen: Any) -> None:
        self.link, theirs = socket.socketpair()
        self.words = Words(self.link)
        self.made = 0  # the jobs that it was given
        self.goes_on = False  # it waits for the next one
        self.why: str | None = None  # why it does not, if its conductor has said so
        self.said: str | None = None  # what the players of a job that stays had said of a generation that it did not go on with
        with theirs:
            popen["stdin"] = theirs
            self.process = subprocess.Popen(command, **popen)

    def hears(self, wait: float = 0) -> dict | None:
        """The conductor's next word. None: there is none within ``wait`` seconds, or it has ended."""
        return self.words.next(wait)

    def _asks(self, label: str, command: list[str], log: str, more: dict) -> None:
        self.goes_on = False
        self.link.sendall(json.dumps({"label": label, "argv": command, "log": log, **more}).encode() + b"\n")

    def first(self, label: str, command: list[str], log: str, **more: Any) -> Job:
        """The job that the block begins with. It waits for the gate, and its log tells of that. A conductor that has ended already gives it its own
        exit code. ``more``: ``next``, the job after it, when that one may be started ahead (rl_run_block.Ahead)."""
        with contextlib.suppress(OSError):
            self._asks(label, command, log, more)
        self.made = 1
        return Job(self)

    def begins(self, label: str, command: list[str], log: str, **more: Any) -> Job | str:
        """A further job, which the conductor starts, or why it does not: then the block is over."""
        try:
            self._asks(label, command, log, more)
        except OSError:
            return "its conductor has ended"
        word = self.hears(ANSWER_S)
        self.said = (word or {}).get("said") or None
        if word is None or word["over"] is not None:
            return "its conductor has ended, or does not answer" if word is None else word["over"]
        self.made += 1
        return Job(self)

    def end(self) -> None:
        """Nothing of the block is left after this. No job runs, or it is stopped with the conductor."""
        self.goes_on = False
        self.link.close()
        if self.process.returncode is None:
            ends(self.process)


class Job:
    """One job of a block, for the supervisor's ``launch`` a child like any other (chess_anti_engine/utils/child_group.py): ``pid`` is the conductor's,
    which leads the group that a stop must reach, and ``returncode`` the job's."""

    def __init__(self, block: Block) -> None:
        self.block, self.pid = block, block.process.pid
        self.code: int | None = None

    @property
    def returncode(self) -> int | None:
        """The job's exit code, once its conductor waits for the next one: nothing is left of the job then. Of a conductor that does not
        go on, only when it has been reaped, with its whole group; its own code stands in when it said none of the job."""
        while self.code is None and (word := self.block.hears()) is not None:
            self.code, self.block.goes_on, self.block.why = word.get("code"), word.get("goes_on", False), word.get("why")
        ended = self.block.process.returncode
        return self.code if self.code is not None and (self.block.goes_on or ended is not None) else ended

    def poll(self) -> int | None:
        return self.block.process.poll()

    def wait(self) -> int | None:
        return self.block.process.wait()


# ── Early play ─────────────────────────────────────────────────────────────


NOT_EARLY = "not_early"  # in a job's ``*_AHEAD`` line and in the end record: why its players had loaded and not begun before its turn


def older_net(start: dict) -> bool:
    """Whether this run's generations are played by the net of the one before the last, by its start record or its table."""
    return bool((start.get("block") or {}).get("older_net"))


def trainer_first(start: dict) -> bool:
    """Whether players that begin before their job's turn wait until the trainer beside them has made its first update."""
    return bool((start.get("block") or {}).get("trainer_first"))


def trainer_holds(start: dict) -> bool:
    """Whether the trainer takes all memory that its learn step will ask for before those players begin."""
    return bool((start.get("block") or {}).get("trainer_holds"))


def _unmade(folder: Path) -> Path:
    """The place where a generation's folder gets its mark. One that was killed there left it, and nothing was played in it: it goes."""
    new = folder.with_name(f".{folder.name}.new")
    shutil.rmtree(new, ignore_errors=True)
    return new


PLAYERS_ENDED = "players_ended.json"  # collect.PLAYERS_ENDED: this module is read by programs that load no torch
PLAYERS_IDLE = "players_idle.json"  # collect.PLAYERS_IDLE, of players that stay


def stays(start: dict) -> str | None:
    """When the players of a job that stays for its block begin with the next generation, one of ``STAYS``; None: every generation has a job of its own."""
    return (start.get("block") or {}).get("stays")


def players_stay(start: dict) -> bool:
    """Whether the players of this run may play several generations in a row (players_ahead.Crew)."""
    return stays(start) is not None


def rest_s(start: dict) -> int:
    """For how many seconds after the last work of a generation the card rests; 0: it does not."""
    return (start.get("block") or {}).get("rest_s", 0)


def trainer_later_s(start: dict) -> int:
    """By how many seconds more the trainer waits than the players who begin after the card's rest; 0: it does not."""
    return (start.get("block") or {}).get("trainer_later_s", 0)


def ended(player: dict) -> float:
    """When a player of a sealed collect had its last record (``time.time``). ``player``: its entry in stats.json."""
    return player["started_at"] + player["wall_seconds"]


def grown(second: dict[str, dict], now: dict[str, dict]) -> str | None:
    """Which limit is passed, or None. Both: {a player's number, or ``trainer``: what it holds (players_ahead.holds)}, after the block's second generation and now. What is
    missing in one of them is not compared."""
    for kind, where in (("anon_mib", "of the machine's memory"), ("card_mib", "of the card's")):
        more = {p: now[p].get(kind, 0) - second[p].get(kind, 0) for p in second if p in now}
        players = {p: x for p, x in more.items() if p != "trainer"}
        for who, x, most in (*((f"player {p}", x, PLAYER_MORE_MIB) for p, x in players.items()), ("the players together", sum(players.values()), PLAYERS_MORE_MIB),
                             ("the trainer", more.get("trainer", 0), TRAINER_MORE_MIB)):
            if x > most:
                return f"{LIMIT}: {who}: {x} MiB more {where} than after the block's second generation, and {most} are allowed"
    return None


def played_out(folder: Path, players: int) -> bool:
    """Whether each player of an unsealed collect has written its last record."""
    return len(list((folder / "collect/procs").glob("*/done.json"))) == players


def seals_beside_ends(start: dict) -> bool:
    """Whether a job of this run seals its collect while its players are still ending (collect.Leaving), by its start record or its table."""
    return bool(start.get("seal_beside_ends"))


def begins_early(folder: Path) -> None:
    """The folder of a generation whose job plays before its turn. There is none yet, and it is there only with its file: a resume knows it by that."""
    check(not os.path.lexists(folder), f"{folder.name} is there already")
    new = _unmade(folder)
    new.mkdir()
    write(new / EARLY, {"begun_ns": time.time_ns(), "pid": os.getpid()})
    os.rename(new, folder)


def only_early(folder: Path) -> bool:
    """Whether a generation's folder holds nothing but what was played before its job's turn: nothing sealed, trained or rejected."""
    return (os.path.lexists(folder / EARLY) and {p.name for p in folder.iterdir()} <= {EARLY, "collect"}
            and not os.path.lexists(folder / "collect/manifest.json"))


def still_plays(folder: Path) -> bool:
    """Whether the job runs that has begun to play in this generation's folder and has had no turn yet."""
    with contextlib.suppress(OSError, ValueError, KeyError):
        return os.path.exists(f"/proc/{int(read(folder / EARLY)['pid'])}")
    return False


def early_folders(run: Path) -> list[Path]:
    """The generations of a run that hold early play and no more, where a job left them."""
    return sorted(p.parent for p in run.glob(f"*/loop/gen_*/{EARLY}") if only_early(p.parent))


def puts_away(run: Path, folder: Path, log: str) -> dict | None:
    """Moves what early play left in a generation's folder aside, whole. Nothing may still write there. ``log``: of the job that plays the generation anew, whose
    label and attempt name the new place. None: there is nothing. Else what is lost, for that log."""
    _unmade(folder)
    if not os.path.lexists(folder):
        return None
    check(only_early(folder), f"{folder.name} holds more than early play")
    to = run / PUT_AWAY / Path(log).stem.rpartition("_")[0]
    to.parent.mkdir(exist_ok=True)
    check(not os.path.lexists(to), f"{to.name} was put away before")
    os.rename(folder, to)
    return {"seconds": _played_s(to), "to": str(to.relative_to(run))}


def _played_s(folder: Path) -> float:
    """From the start of its job to the last file that a player wrote; 0 when none has. A crash of the machine can leave the first file empty: then by its own time."""
    begun = (folder / EARLY).stat().st_mtime_ns
    with contextlib.suppress(ValueError, KeyError, TypeError):
        begun = int(read(folder / EARLY)["begun_ns"])
    return round(max([0, *(p.lstat().st_mtime_ns - begun for p in (folder / "collect").rglob("*") if not p.is_dir())]) / 1e9, 1)


def moved_by_resume(run: Path, attempt: int) -> list[tuple[str, float, str]]:
    """The early play that the attempt before this one left: (the generation's label, its seconds, where it lies now)."""
    return [(f"{p.parts[-4]}-{int(p.parent.name[4:])}", _played_s(p.parent), str(p.parent.relative_to(run))) for p in sorted(run.glob(f"aside/{attempt:02d}/*/loop/gen_*/{EARLY}"))]


def thrown_away(run: Path, sealed: set[str]) -> list[dict]:
    """All early play of the run that is in no sealed generation: what lies aside, and what a job had gone on with that then came to nothing. ``sealed``: the names of
    the job records that made a generation. ``turn``: the job had had its turn, and what its players played from there on is in its own time. From the files alone, so a
    recount finds the same."""
    out: dict[tuple[str, int], dict] = {}
    for pattern, late in ((f"{PUT_AWAY}/*/{EARLY}", False), (f"aside/*/*/loop/gen_*/{EARLY}", True), (f"closed/*/loop/gen_*/{EARLY}", False)):
        for p in run.glob(pattern):
            at = p.relative_to(run).parts
            if at[0] == PUT_AWAY:
                label, _, k = at[1].rpartition("_a")
                attempt = int(k)
            else:  # a resume moves what the attempt before it left; what a close moves is the last one's
                label, attempt = f"{at[-4]}-{int(at[-2][4:])}", int(at[1]) - 1 if late else len(list((run / "attempts").iterdir())) - 1
            out[label, attempt] = {"label": label, "attempt": attempt, "seconds": _played_s(p.parent), "turn": False}
    for pattern in ("jobs/*.log", "aside/*/jobs/*.log", "closed/jobs/*.log"):
        for p in run.glob(pattern):
            label, _, at = p.stem.rpartition("_a")
            if p.stem not in sealed and (s := early_s(p.read_text(errors="replace"), "RUN")) is not None:
                out[label, int(at[:2])] = {"label": label, "attempt": int(at[:2]), "seconds": s, "turn": True}
    return [out[k] for k in sorted(out, key=lambda k: (k[1], k[0]))]


def silent(folder: Path, players: int, begun: float, now: float) -> dict[int, int]:
    """The players of an unsealed collect that have written nothing for so long that they may hang, each with the seconds. One at play writes at every turn
    (``collect._Journal``). One that has written nothing yet: since the collect's plan was written, or since ``begun``, when their job began, by the clock of the
    file times."""
    collect = folder / "collect"
    if os.path.lexists(collect / "manifest.json"):
        return {}
    out = {}
    with contextlib.suppress(FileNotFoundError):
        begun = (collect / "plan.json").stat().st_mtime
    for k in range(players):
        own = collect / f"procs/{k:02d}"
        if os.path.lexists(own / "done.json"):
            continue
        with contextlib.suppress(FileNotFoundError):  # the seal takes the players' folders away
            wrote = [p.stat().st_mtime for p in own.iterdir()] if own.is_dir() else []
            last = max(wrote, default=begun)
            if now - last >= (SILENT_S if wrote else LOADING_S):
                out[k] = int(now - last)
    return out


# ── What the logs must show ────────────────────────────────────────────────


def _line(log: str, word: str) -> dict | None:
    said = [x for x in log.splitlines() if x.startswith(f"{word} ")]
    return json.loads(said[0].partition(" ")[2]) if len(said) == 1 else None


def place(log: str, tag: str) -> dict | None:
    """Where in its block a job was: {"first": the block's first job, "index": from 0, "conductor": a pid}; None: the log does not say it once."""
    return _line(log, f"{tag}_BLOCK")


def ahead(log: str, tag: str) -> int | None:
    """How many players of this generation had loaded before its turn: {"players": how many, ...} or {"why": why none had}. None: the log does not say it once."""
    said = _line(log, f"{tag}_AHEAD")
    return None if said is None else said.get("players", 0)


def early_s(log: str, tag: str) -> float | None:
    """For how many seconds these players had played before their job's turn; None: they had not."""
    return (_line(log, f"{tag}_AHEAD") or {}).get("played_seconds")


def not_early(log: str, tag: str) -> str | None:
    """Why no player of this generation had begun before its job's turn. Empty: the log does not say it. None: one had, or the generation begins its block, where none can."""
    said = _line(log, f"{tag}_AHEAD") or {}
    if (place(log, tag) or {"index": 0})["index"] == 0 or "played_seconds" in said or said.get("thrown_away"):
        return None
    return said.get("why") or said.get(NOT_EARLY) or ""


def not_used(log: str, tag: str) -> dict | None:
    """Of the early play that this job did not go on with: {"why": ..., "seconds": ..., "to": the folder in the run}. None: there was none."""
    said = _line(log, f"{tag}_AHEAD") or {}
    return {"why": said["why"], **said["thrown_away"]} if said.get("thrown_away") else None


def said_ahead(log: str, tag: str) -> dict:
    """All that the log says of the generation's players at its turn. In a run whose block is one job also ``cut``, why the block before this one ended early (missing: it did not, or
    nobody knows it any more), and ``no_players``, why none stay."""
    return _line(log, f"{tag}_AHEAD") or {}


def told(log: str, tag: str) -> bool:
    """Whether a conductor wrote in this log: every job inside a block has such a log, and no other job."""
    return any(x.startswith((f"gpu_gate: {TOOL}: ", f"{tag}_BLOCK ")) for x in log.splitlines())


def admission(log: str, code: int, tool: str, tag: str, passes: tuple[str, ...]) -> None:
    """``tied_control.admission`` inside a block. The conductor passed the gate, in this log when the block begins with this job, and the job
    ``tool`` inherited the pass. A refusal is the conductor's, before it started anything, or the job's that could not hold the device."""
    at, card = place(log, tag), _line(log, f"{tag}_GPU")
    if at is None or card is None:
        check(code == 8, "no place in a block")
        return tc.admission(log, True, code, TOOL, tag)
    prefix = f"gpu_gate: {TOOL}: "
    said = [x[len(prefix):] for x in log.splitlines() if x.startswith(prefix) and not x.startswith(prefix + "note:")]
    check(card["status"] in passes and said == ([] if at["index"] else [card["status"]]), "no full pass of the gate at the beginning of the block")
    return tc.admission(log, True, code, tool, tag, INHERITED)


def follows(job: dict, before: dict, label: str, most: int) -> bool:
    """Whether a job of the trace (its attempt, code, ``gpu`` and ``block``) has the place that it says: it begins a block, or it is the next one
    of the block of the job just ``before`` it, which ended well, in the same attempt and on a card that both had alone."""
    at = job["block"]
    if at["index"] == 0:
        return at["first"] == label
    return (at["index"] < most and before.get("block") == {**at, "index": at["index"] - 1} and before["code"] == 0
            and before["attempt"] == job["attempt"] and all((x.get("gpu") or {}).get("status") == "OK" for x in (before, job)))
