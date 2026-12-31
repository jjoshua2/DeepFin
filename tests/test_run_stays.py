"""A block that one job makes (``block.stays``), without a net: the supervisor's own ``launch`` and the real conductor, whose job is a made-up one that speaks as rl_run_phase.stays
does; what a table may ask, what a log must show, and the limits. The tiny line that such jobs make is in tests/test_job_stays.py. No GPU: the card is block_tiny's."""

from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chess_anti_engine.simple_rl import held_memory
from chess_anti_engine.simple_rl.phase_stamps import QUOTED
from chess_anti_engine.utils import child_group, gpu_gate
from scripts import rl_run_block, rl_run_phase, run_block, run_control, run_table, vn_control
from scripts.tied_prepare import read, write
from tests import block_tiny as bt
from tests import run_tiny as rt
from tests.held_stand_in import StandInCard
from tests.test_run_block import ROOM, Bench

# The job. Its two players only sleep. What it does while it learns a generation stands in plan.json, and what it answers when it is asked whether it goes on with one, in fits.json.
KEEPS = """import json, os, signal, socket, subprocess, sys, time
link, heard = socket.socket(fileno=int(os.environ.pop('RUN_STAYS'))), b''
def hears():
    global heard
    while b'\\n' not in heard:
        heard += link.recv(4096) or sys.exit('nobody is there')
    word, _, heard = heard.partition(b'\\n')
    return json.loads(word)
def tells(**word):
    link.sendall(json.dumps(word).encode() + b'\\n')
def writes_to(path):
    to = os.open(path, os.O_WRONLY | os.O_APPEND)
    os.dup2(to, 1), os.dup2(to, 2), os.close(to)
def until(so):
    end = time.monotonic() + 60
    while not so():
        time.monotonic() < end or sys.exit('60 seconds')
        time.sleep(0.01)
def lost():
    return any(p.poll() is not None for p in players)
def played_out(n):
    for p in range(2):
        os.makedirs(f'gen-{n}/collect/procs/{p:02d}')
        open(f'gen-{n}/collect/procs/{p:02d}/done.json', 'w').close()
def does(what, n):
    return json.load(open(what + '.json')).get(str(n)) if os.path.exists(what + '.json') else None
n, turn = int(sys.argv[1]), hears()
players = [subprocess.Popen(['sleep', '600'], stdin=subprocess.DEVNULL) for _ in range(2)]
tells(players=[p.pid for p in players])
says = {**turn['begins'], 'plays': 1}
def is_let_in():
    print('gpu_gate: rl_run_phase: OK inherited', 'RUN_ADMITTED', sep=chr(10), flush=True)
is_let_in()
while True:
    print('RUN_AHEAD ' + json.dumps({**says, 'players': 2}), flush=True)
    exec(does('collects', n) or '')
    after, why = turn['next'], None
    if after is not None:
        tells(asks=after['label'])
        if (why := hears()['why']) is None:
            os.makedirs(f'gen-{n + 1}/collect')
            json.dump({'begun_ns': time.time_ns(), 'pid': os.getpid()}, open(f'gen-{n + 1}/early.json', 'w'))
            print(f'a player says something of {n + 1}', file=open(after['words'], 'a'), flush=True)
    exec(does('learns', n) or '')
    print(f'made {n}', os.getpid(), flush=True)
    if after is None or why is not None or lost():
        if after is not None:
            tells(ends=why or 'a player is gone')
        for p in players:
            p.kill(), p.wait()
        sys.exit(0)
    writes_to(after['words'])
    print('between two', flush=True)
    tells(made=True)
    exec(does('between', n) or '')
    hears() == {'turn': True} or sys.exit('no turn')
    fits = does('fits', n + 1)
    tells(fits=fits)
    fits is None or sys.exit(1)
    turn, n = hears(), n + 1
    words = open(after['words']).read()
    writes_to(turn['log'])
    is_let_in()
    exec(does('admitted', n) or '')
    os.write(1, words.encode())
    tells(passed=len(words))
    says = {'plays': says['plays'] + 1, 'played_seconds': 1.5}
    os.unlink(f'gen-{n}/early.json')
"""


class Stays(Bench):
    """A run of ``of`` generations whose blocks are made by one job each."""

    def __init__(self, at: Path, monkeypatch: pytest.MonkeyPatch, of: int = 5, most: int = 3, room: dict | None = None, **world: Any) -> None:
        super().__init__(at, monkeypatch, most=most, ahead={**ROOM, **(room or {})})
        block = {"generations": most, "lanes": 1, "players_ahead": True, "older_net": True, "trainer_first": True, "trainer_holds": True, "stays": "at_seal"}
        self.walk.si["block"] = block
        (self.run / "start.json").unlink()
        write(self.run / "start.json", self.walk.si)
        self.walk.start_hash = run_control.sha(self.run / "start.json")
        self.walk.plan = [{"label": f"A-{n}", "n": n, "line": "A", "generation": n} for n in range(1, of + 1)]
        self.walk.dest, self.walk.meanwhile = lambda spec: self.run / f"gen-{spec['n']}", lambda label: None
        self.walk.argv = lambda spec: [sys.executable, "-c", KEEPS, str(spec["n"])]
        self.marker = at / "TB-HOLD"
        if world:
            self.has(**world)

    def has(self, **more: Any) -> None:
        self.world.write_text(json.dumps({**read(self.world), **more}))

    def job(self, what: str, **says: str) -> None:
        """``what`` it does or says, by generations: ``g2=...``."""
        (self.run / f"{what}.json").write_text(json.dumps({k[1:]: x for k, x in says.items()}))

    def makes(self) -> SimpleNamespace:
        r = self.launch(KEEPS, [str(self.n + 1)])
        r.said = run_block.said_ahead(r.text, "RUN")
        r.lines = r.text.splitlines()
        return r


@pytest.fixture
def stays(tmp_path, monkeypatch) -> Iterator[Any]:
    made: list[Stays] = []

    def make(**more: Any) -> Stays:
        made.append(Stays(tmp_path / str(len(made)), monkeypatch, **more))
        return made[-1]

    yield make
    for b in made:
        b.walk.end_block("the test ends")
    assert all(b.alone() for b in made)


# ── The conductor ──────────────────────────────────────────────────────────


def test_one_job_makes_the_block_and_every_generation_has_a_log_of_its_own(stays, capsys):
    b = stays()
    made = [b.makes() for _ in range(5)]
    assert [(r.code, r.interrupted, r.place["first"], r.place["index"], r.said["plays"]) for r in made] == [
        (0, None, "A-1", 0, 1), (0, None, "A-1", 1, 2), (0, None, "A-1", 2, 3), (0, None, "A-4", 0, 1), (0, None, "A-4", 1, 2)]
    pids = [r.lines[-1].split()[-1] for r in made]
    assert (len(set(pids[:3])), len(set(pids[3:])), len(set(pids))) == (1, 1, 2)
    first, second, third = (r.lines for r in made[:3])
    card, asked = '"foreign": [], "memory_used_mib": {}, {}"status": "OK", "utilisation_pct": {}', '"not_asked": "its players play already", '
    assert first[-5:] == [f"RUN_GPU {{{card.format(3000, '', 0)}}}", "gpu_gate: rl_run_phase: OK inherited", "RUN_ADMITTED", 'RUN_AHEAD {"why": "it begins a block", "plays": 1, "players": 2}', f"made 1 {pids[0]}"]
    assert second == [f"RUN_BLOCK {json.dumps(made[1].place, sort_keys=True)}", f"RUN_GPU {{{card.format('null', asked, 'null')}}}",
                      "gpu_gate: rl_run_phase: OK inherited", "RUN_ADMITTED", "a player says something of 2", "between two", 'RUN_AHEAD {"plays": 2, "played_seconds": 1.5, "players": 2}', f"made 2 {pids[0]}"]
    assert third[4] == "a player says something of 3"
    for r in made:
        b.walk.admission(r.text, 0)
    assert capsys.readouterr().out == "the block is over after 3 of at most 3 generations: it has made its 3 generations\n"  # and the last one is open until the walk ends
    assert b.walk.cut is None


def _cut(b: Stays, why: str, capsys: Any, *, first: int = 1) -> SimpleNamespace:
    """The generation that learns comes to its end, its block is over because of ``why``, and the next one begins a block with other players and says so."""
    r = b.makes()
    assert (r.code, r.interrupted, r.lines[-2 if any(x.startswith("ahead: ") for x in r.lines) else -1].split()[:2]) == (0, None, ["made", str(first)])
    assert b.walk.block is None
    assert b.alone()
    assert f"the block is over after 1 of at most 3 generations: {why}\n" in capsys.readouterr().out
    b.marker.unlink(missing_ok=True)
    b.has(memory_gib=2**10)
    then = b.makes()
    assert (then.code, then.place["index"], then.said["cut"], then.said["plays"]) == (0, 0, why, 1)
    return then


ENDS_THEM = "until(lost)"


def test_a_hold_ends_the_players_and_lets_the_trainer_come_to_its_end(stays, capsys):
    b = stays()
    b.job("learns", g1="open('../TB-HOLD', 'w').close()\n" + ENDS_THEM)
    then = _cut(b, "TB-HOLD lies beside the run", capsys)
    assert then.said["thrown_away"]["to"] == "early/A-2_a00"
    assert run_block.only_early(b.run / "early/A-2_a00")


def test_too_little_memory_ends_the_players_before_it_can_stop_the_supervisor(stays, capsys):
    b = stays(room={"host_gib": 1})
    b.job("learns", g1="""at = '../programs/world.json'
world = json.load(open(at))
open(at + '.new', 'w').write(json.dumps({**world, 'memory_gib': 19}))
os.rename(at + '.new', at)
""" + ENDS_THEM)
    _cut(b, "only 19 GiB of the machine's memory are free, and the supervisor starts no job with less than 20", capsys)


@pytest.mark.parametrize("why", ["hold", "memory"])
def test_players_get_no_leave_to_play_when_it_is_forbidden_or_the_room_is_missing(stays, capsys, why):
    """The room for what is still to come. What the players hold is in use already."""
    b = stays(memory_gib=ROOM["host_gib"] - 1 if why == "memory" else 2**10)
    if why == "hold":
        b.job("collects", g1="open('../TB-HOLD', 'w').close()\ntime.sleep(1)\nassert not lost()")  # a play that has its turn goes on to its end under a hold
    then = _cut(b, "TB-HOLD lies beside the run" if why == "hold" else "25 GiB of the machine's memory are free, and 26 are wanted", capsys)
    assert "thrown_away" not in then.said


def test_a_trainer_that_is_late_after_the_last_record_loses_its_players_and_not_its_generation(stays, capsys):
    """Late counts from the last record of all, and only then: a trainer may take as long as the play beside it."""
    b = stays(late_s=1.0)
    b.job("learns", g1="time.sleep(2)\nassert not lost()\nplayed_out(2)\nat = time.monotonic()\n" + ENDS_THEM + "\nassert time.monotonic() - at >= 1")
    _cut(b, "the trainer was not done 1 s after the last record of the play beside it", capsys)


def test_a_player_that_is_lost_beside_the_trainer_ends_the_block_after_its_generation(stays, capsys):
    b = stays()
    b.job("learns", g1="players[1].kill(), players[1].wait()")
    then = _cut(b, "a player is gone", capsys)
    assert then.said["thrown_away"]["seconds"] == 0


@pytest.mark.parametrize("how", ["fits", "lost", "says", "other"])
def test_a_job_that_does_not_go_on_leaves_the_generation_to_the_next_block(stays, capsys, how):
    """It is asked before its turn: so nothing was admitted yet, and the log is the next block's. What its players said stands there, quoted."""
    b = stays()
    if how == "fits":
        b.job("fits", g2="collect process 1 has ended")
    if how == "lost":
        b.job("between", g1="sys.exit(7)")
    if how == "says":
        b.job("between", g1="tells(ends='a player ended while it waited'), sys.exit(1)")
    assert b.makes().code == 0
    assert b.walk.block.goes_on
    why = {"fits": "collect process 1 has ended", "lost": "the job that stays has ended with 7", "says": "a player ended while it waited",
           "other": "the job that stays was to go on with another generation"}[how]
    r = b.launch(KEEPS, ["2", *(["--more"] if how == "other" else [])])  # another command than the one that it was named with
    text = r.text
    said, at = run_block.said_ahead(text, "RUN"), run_block.place(text, "RUN")
    assert at is not None
    assert (r.code, at["index"], said["cut"], said["thrown_away"]["to"]) == (0, 0, why, "early/A-2_a00")
    i = text.splitlines().index("ahead: a player says something of 2")
    assert text.splitlines()[i - 1].startswith("RUN_GPU ")
    assert text.splitlines()[i + 1] == "ahead: between two"
    assert f"the block is over after 1 of at most 3 generations: {why}\n" in capsys.readouterr().out
    b.walk.admission(text, 0)


@pytest.mark.parametrize("how", ["failed", "killed", "conductor", "stop"])
def test_whatever_ends_the_job_ends_its_players(stays, monkeypatch, how):
    ends = {"failed": "sys.exit(3)", "killed": "os.kill(os.getpid(), signal.SIGKILL)", "conductor": "os.kill(os.getppid(), signal.SIGKILL)\ntime.sleep(60)", "stop": "open('ready', 'w').close()\ntime.sleep(60)"}[how]
    b = stays()
    b.job("learns", g2=ends)
    monkeypatch.setattr(vn_control, "stop_reason", lambda *a: "marker" if (b.run / "ready").exists() else None)
    assert b.makes().code == 0
    r = b.makes()
    assert (r.code, r.interrupted) == {"failed": (3, None), "killed": (-9, None), "conductor": (-9, None), "stop": (-15, "marker")}[how]
    assert b.alone()
    if how != "conductor":
        assert r.lines[-1] == "ahead: a player says something of 3"


def test_a_log_has_the_players_words_also_when_the_job_is_killed_before_it_brings_them(stays):
    """And it says once what became of the players. The supervisor reads both: whether a first move was played, and how many had loaded. Before the gate has let the job in for this
    generation nothing is its play: it is only quoted."""
    dies = "os.kill(os.getpid(), signal.SIGKILL)"
    for k, (stage, more) in enumerate((("between", {"g1": f"tells = lambda **word: (link.sendall(json.dumps(word).encode() + b'\\n'), hears(), {dies})"}), ("admitted", {"g2": dies}))):
        b = stays()
        b.job(stage, **more)
        assert b.makes().code == 0
        r = b.makes()
        assert (r.code, r.place["index"]) == (-9, 1)
        said = ["a player says something of 2", "between two"]
        assert r.lines[2:] == [*(["gpu_gate: rl_run_phase: OK inherited", "RUN_ADMITTED", *said] if k else [f"{QUOTED}{x}" for x in said]),
                               'RUN_AHEAD {"why": "the job ended before its players had loaded"}']


def test_nobody_plays_on_beside_a_foreign_job(stays, tmp_path):
    """The owner allows to share the card. Then every generation asks the gate anew, with players of its own."""
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    with Path(bt.DEVICE).open("w") as device:
        other = subprocess.Popen(["sleep", "600"], cwd=foreign, env={}, stdout=device)
    try:
        b = stays(foreign=other.pid)
        leave = b.at / "home" / gpu_gate.SHARING_FILE.removeprefix("~/")
        leave.parent.mkdir(parents=True)
        leave.write_text(f"{datetime.datetime.now().astimezone().date()}\nforeign={foreign}\n")
        made = [b.makes() for _ in range(2)]
        assert [json.loads(x.partition(" ")[2])["status"] for r in made for x in r.lines if x.startswith("RUN_GPU ")] == ["OK shared"] * 2
        assert [(r.code, r.place["index"], r.said["plays"]) for r in made] == [(0, 0, 1)] * 2
        assert not any("a player says something" in r.text for r in made)
        assert not list(b.run.glob("gen-*"))
    finally:
        other.kill()
        other.wait()


def test_a_foreign_job_between_two_generations_ends_the_block(stays, capsys):
    b = stays()
    assert b.makes().code == 0
    other = subprocess.Popen([sys.executable, "-c", f"import time\nf = open({bt.DEVICE!r})\nprint(flush=True)\ntime.sleep(60)"], stdout=subprocess.PIPE)
    try:
        assert other.stdout is not None
        other.stdout.readline()
        r = b.makes()
        assert (r.code, r.place) == (8, None)
        assert f"REFUSED: a process holds the GPU device: pid {other.pid}" in r.text
        assert f"after 1 of at most 3 generations: a process holds the GPU device: pid {other.pid}" in capsys.readouterr().out
    finally:
        other.kill()
        other.wait()
    b.n -= 1
    (b.run / "jobs/A-2_a00_0.log").unlink()
    r = b.makes()
    assert (r.code, r.said["cut"].split(":")[0]) == (0, "a process holds the GPU device")  # the refused try did not hide why


def test_a_query_of_somebody_else_ends_no_block_and_begins_none(stays, capsys):
    """It holds the device until the driver answers, which beside players at work took up to three minutes (card test 2, 2026-12-28). A program of the system without an argument stands
    for nvidia-smi. A block's first look, the full gate, refuses it: there the supervisor waits and asks again."""
    program = Path(shutil.which("cat") or "").resolve()
    b = stays(most=5, query=program.name)
    assert b.makes().code == 0
    with Path(bt.DEVICE).open("w") as device:
        asks = subprocess.Popen([str(program)], stdin=subprocess.PIPE, stdout=device)
    job = None
    try:
        r = b.makes()
        assert (r.code, r.place["index"], r.said["plays"]) == (0, 1, 2)
        assert json.loads(next(x for x in r.lines if x.startswith("RUN_GPU ")).partition(" ")[2])["queries"] == [f"pid {asks.pid}: {program}"]
        job = subprocess.Popen([sys.executable, "-c", f"import time\nf = open({bt.DEVICE!r})\nprint(flush=True)\ntime.sleep(60)"], stdout=subprocess.PIPE)
        assert job.stdout is not None
        job.stdout.readline()
        assert b.makes().code == 8
        assert f"after 2 of at most 5 generations: a process holds the GPU device: pid {job.pid}" in capsys.readouterr().out
        job.kill()
        job.wait()
        b.n -= 1
        (b.run / "jobs/A-3_a00_0.log").unlink()
        r = b.makes()
        assert (r.code, r.place) == (8, None)
        assert f"REFUSED: a process holds the GPU device: pid {asks.pid}" in r.text
    finally:
        for x in (asks, job):
            if x is not None:
                x.kill()
                x.wait()


def test_a_conductor_that_fails_says_why_before_it_ends_its_job(stays, monkeypatch, capsys):
    """That end may take minutes, and the supervisor does not wait so long for an answer."""
    monkeypatch.setattr(run_block, "ANSWER_S", 3)
    b = stays(fails=1)
    first = b.makes()
    r = b.makes()
    why = capsys.readouterr().out.partition("after 1 of at most 3 generations: ")[2].splitlines()[0]
    assert re.fullmatch(r"its conductor failed: RuntimeError: made up, in two lines \(block_tiny\.py:\d+ looks < rl_run_block\.py:\d+ stays\)", why)
    assert (first.code, r.code, r.place["first"], r.place["index"], r.said["cut"]) == (0, 0, "A-2", 0, why)


def _asks_on(b: Stays, log: str) -> Any:
    """What the conductor answers to the request for the next generation, once it has ended by itself. It is not reaped here: with it its supervisor would lose the group that it
    has to end."""
    label = f"A-{b.n + 1}"
    said = b.walk.block.begins(label, [sys.executable, "-c", KEEPS, str(b.n + 1)], str(b.run / "jobs" / log), next=b.walk.next_job(label), folder=str(b.run / f"gen-{b.n + 1}"))
    deadline = time.monotonic() + 60
    while child_group.child_running(b.walk.block.process):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    return said


def test_a_conductor_that_fails_leaves_the_last_log_of_its_job_as_it_is(stays):
    """That log is final: its digest stands in the job's record. The conductor has the time to write its error, which it has not once a supervisor stops it."""
    b = stays(fails=1)
    first = b.makes()
    why = _asks_on(b, "A-2_a00_0.log")
    assert (first.code, first.file.read_text()) == (0, first.text)
    assert why.startswith("its conductor failed: RuntimeError: made up")
    b.walk.end_block(why)
    assert not bt.left(b.run)


def test_a_conductor_that_fails_in_its_jobs_turn_is_no_good_end(stays):
    """As when it cannot open the log of a generation that it has promised. What the supervisor takes for the job's exit code is the conductor's then."""
    b = stays()
    first = b.makes()
    b.walk.playing = job = _asks_on(b, "none/A-2_a00_0.log")
    assert job.returncode is None
    assert b.walk.block.why.startswith("its conductor failed: FileNotFoundError: ")
    b.walk.end_block(b.walk.block.why)
    assert (first.code, job.returncode, first.file.read_text()) == (0, 1, first.text)
    assert not bt.left(b.run)


def test_three_blocks_in_a_row_that_end_at_a_memory_limit_are_said_loudly_and_stop_nothing(stays, capsys):
    b, why = stays(of=9), "a memory limit: the trainer: 2100 MiB more"
    b.job("learns", **{f"g{n}": f"why = {why!r}" for n in (1, 2, 3)}, g4="why = 'another reason'")
    said = []
    for _ in range(5):
        assert b.makes().code == 0
        said.append([x for x in capsys.readouterr().out.splitlines() if x.startswith("BLOCKS CUT SHORT")])
    assert said == [[], [], [f"BLOCKS CUT SHORT: the last 3 blocks ended at a memory limit. Nothing is stopped for that. The last one: {why}"], [], []]
    assert b.walk.limited == 0


def test_only_players_of_this_job_are_ended(monkeypatch, tmp_path):
    """By their numbers, of which one may be another process's by now."""
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(rl_run_block.os, "kill", lambda pid, how: killed.append((pid, how)))
    monkeypatch.setattr(gpu_gate, "process_table", lambda _: {701: (1000, 700), 702: (1000, 1)})
    x: Any = object.__new__(rl_run_block.Staying)
    x.early, x.why, x.over, x.supervisor, x.players, x.process = True, None, None, os.getppid(), [701, 702, 703], SimpleNamespace(pid=700)
    x.next = {"unless": str(tmp_path / "HOLD"), "folder": str(tmp_path)}
    monkeypatch.setattr(vn_control, "mem_available_kib", lambda: 64 << 20)
    x.looks()
    assert killed == []
    (tmp_path / "HOLD").touch()
    for _ in range(2):
        x.looks()
    assert killed == [(701, signal.SIGKILL)]
    assert x.why == "HOLD lies beside the run"


def test_the_words_on_a_socket_come_one_by_one_and_its_end_is_seen():
    ours, theirs = socket.socketpair()
    with ours, theirs:
        words = run_block.Words(theirs)
        ours.sendall(b'{"a": 1}\n{"b"')
        assert (words.next(5), words.next(), words.over) == ({"a": 1}, None, False)
        ours.sendall(b": 2}\n")
        ours.close()
        assert (words.next(5), words.next(5), words.over) == ({"b": 2}, None, True)
        at = time.monotonic()
        assert words.next(5) is None
        assert time.monotonic() - at < 1


# ── The table, the record and the limits ───────────────────────────────────

ASKS = {"generations": 3, "lanes": 1, "players_ahead": True, "older_net": True, "trainer_first": True, "trainer_holds": True, "stays": "at_seal"}


def _table(**block: Any) -> dict[str, Any]:
    beside, cache = block.pop("beside", True), block.pop("cache", 0)
    t: dict[str, Any] = {**rt.a_chain(), "name": "TB", "block": {k: x for k, x in {**ASKS, **block}.items() if x is not None}, "seal_beside_ends": beside}
    for at in (("base_settings",), *(("lines", "A", "limits", "measured_at", x) for x in ("fork", "line"))):
        t = rt.changed(t, (*at, "gumbel_leaf_cache_entries"), cache)
    return t


@pytest.mark.parametrize("order", run_block.STAYS)
def test_a_table_may_ask_for_a_job_that_stays(monkeypatch, order):
    monkeypatch.setattr(run_table, "N_MIN", 1)
    t = run_table.Table(_two(_table(stays=order)))
    assert t.block is not None
    assert t.block["stays"] == order
    assert run_block.stays({"block": t.block}) == order
    assert run_block.players_stay({"block": t.block})
    assert not run_block.players_stay({"block": {**ASKS, "stays": None}})
    assert not run_block.players_stay({})


def test_players_that_stay_may_keep_leaves(monkeypatch):
    """The base line's players may have done so, or the table says that its own do, whatever number of answers it is."""
    monkeypatch.setattr(run_table, "N_MIN", 1)
    assert run_table.Table(_two(_table(cache=4096))).lines["A"].settings["gumbel_leaf_cache_entries"] == 4096
    t = _two(_table())
    t = rt.changed({**t, "run_change": {**t["run_change"], "gumbel_leaf_cache_entries": 16384}}, ("lines", "A", "limits", "measured_at", "line", "gumbel_leaf_cache_entries"), 16384)
    assert run_table.Table(t).lines["A"].settings["gumbel_leaf_cache_entries"] == 16384
    with pytest.raises(ValueError, match="a chain changes nothing but the number of players, their leaf cache and how the network runs"):
        run_table.Table(rt.changed({**t, "run_change": {**t["run_change"], "resign_threshold": -0.8}}, ("lines", "A", "limits", "measured_at", "line", "resign_threshold"), -0.8))


def _two(t: dict) -> dict:
    return rt.changed({**t, "run_change": {**t["run_change"], "collect_procs": 2}}, ("lines", "A", "limits", "measured_at", "line", "collect_procs"), 2)


@pytest.mark.parametrize(("change", "why"), [
    ({"stays": "at once"}, "is no value of it"), ({"stays": True}, "is no value of it"), ({"trainer_holds": None}, "block.stays needs block.trainer_holds"), ({"trainer_holds": False}, "block.stays needs block.trainer_holds"),
    ({"beside": False}, "block.stays needs seal_beside_ends")])
def test_a_table_may_not_ask_for_it_without_what_it_needs(monkeypatch, change, why):
    monkeypatch.setattr(run_table, "N_MIN", 1)
    with pytest.raises(ValueError, match=why):
        run_table.Table(_two(_table(**change)))


def _holds(**mib: int) -> dict[str, dict]:
    """What two players and the trainer hold: 3 GiB each, and so much more by name, ``c`` in front for the card's."""
    return {p: {"anon_mib": 3000 + mib.get(name, 0), "card_mib": 1000 + mib.get(f"c{name}", 0), "files": 9} for p, name in (("0", "a"), ("1", "b"), ("trainer", "t"))}


@pytest.mark.parametrize(("more", "why"), [
    ({}, None), ({"a": 1024, "b": 1024, "t": 2048, "ca": 1024, "cb": 1024, "ct": 2048}, None), ({"a": -5000, "b": 1024}, None),
    ({"b": 1025}, "player 1: 1025 MiB more of the machine's memory than after the block's second generation, and 1024 are allowed"), ({"ca": 1025}, "player 0: 1025 MiB more of the card's than"),
    ({"t": 2049}, "the trainer: 2049 MiB more of the machine's memory than"), ({"ct": 2049}, "the trainer: 2049 MiB more of the card's than")])
def test_what_the_job_and_its_players_may_grow_by(more, why):
    said = run_block.grown(_holds(), _holds(**more))
    assert said is None if why is None else said is not None and said.startswith(f"{run_block.LIMIT}: {why}")


def test_players_together_have_a_limit_of_their_own_and_nothing_is_compared_with_nothing():
    second = {str(p): {"anon_mib": 3000} for p in range(6)}
    assert run_block.grown(second, {p: {"anon_mib": 3341} for p in second}) is None
    assert run_block.grown(second, {p: {"anon_mib": 3342} for p in second}) == (
        "a memory limit: the players together: 2052 MiB more of the machine's memory than after the block's second generation, and 2048 are allowed")
    assert run_block.grown({}, _holds()) is None
    assert run_block.grown(_holds(), {}) is None


@pytest.mark.parametrize(("index", "said", "stats", "why"), [
    (0, {"plays": 1}, 1, None), (2, {"plays": 3}, 3, None), (0, {"no_players": "due"}, None, None), (0, {"plays": 1, "cut": "HOLD"}, 1, None),
    (0, {"plays": 1}, None, "say None, and its log says 1 generations"), (1, {"plays": 2}, 1, "and its log says 2 generations"), (1, {"plays": 1}, 1, "is generation 1 of its players"),
    (0, {}, None, "is generation None of its players"), (1, {"no_players": "due"}, None, "is generation None of its players: due")])
def test_the_log_the_collect_and_the_place_in_the_block_say_the_same_of_the_players(index, said, stats, why):
    args = {"label": "A-7"}, {"index": index}, said, None if stats is None else {"players": 2, "plays": stats}
    if why is None:
        run_control.Run.stayed(*args)
    else:
        with pytest.raises(ValueError, match=why):
            run_control.Run.stayed(*args)


def test_why_a_block_ended_early_goes_into_the_end_record_also_when_the_next_job_made_nothing(tmp_path):
    walk: Any = object.__new__(run_control.Run)
    walk.si, walk.dest = {"block": ASKS}, lambda spec: tmp_path
    at = {"first": "A-7", "index": 0, "conductor": 9}
    log = "\n".join([f"RUN_BLOCK {json.dumps(at)}", 'RUN_AHEAD {"why": "it begins a block", "cut": "TB-HOLD lies beside the run"}'])
    walk.trace = [{"attempt": 0, "code": -15, "gpu": {"status": "OK"}}]
    walk.in_its_place({"kind": "generation", "label": "A-7"}, {"block": at}, log, False)
    assert walk.trace[-1]["cut"] == "TB-HOLD lies beside the run"
    (tmp_path / "collect").mkdir()
    write(tmp_path / "collect/stats.json", {})
    with pytest.raises(ValueError, match="is generation None of its players"):
        walk.in_its_place({"kind": "generation", "label": "A-7"}, {"block": at}, log, True)


# ── The job ────────────────────────────────────────────────────────────────


def test_a_job_becomes_only_the_next_generations_of_its_own_command(monkeypatch):
    mine = ["/py", "-IBu", "/job.py", "generation", "--run", "/r", "--generation", "7", "--skip-resume-files"]
    monkeypatch.setattr(sys, "orig_argv", mine)
    monkeypatch.setattr(sys, "argv", mine[2:])
    due = [*mine[:7], "8", mine[8]]
    for other in (mine, [*mine[:7], "9", mine[8]], [*due, "--own-gpu"], [*mine[:5], "/s", *due[6:]]):
        assert rl_run_phase._becomes(other, 8) == "the job that stays was asked for another command than its own with the next generation"
        assert (sys.orig_argv, sys.argv) == (mine, mine[2:])
    assert rl_run_phase._becomes(due, 8) is None
    assert (sys.orig_argv, sys.argv) == (due, due[2:])


def test_a_trainer_of_a_later_step_counts_its_requests_from_its_beginning(monkeypatch):
    """Others may compute on the card then already. And it wants what the memory was taken for."""
    import numpy as np

    monkeypatch.setattr(held_memory, "Card", StandInCard)
    held, rows, kept = held_memory.HeldMemory(), {"x": np.zeros((100, 700_000), np.uint8), "_skipped": np.zeros(3)}, None
    for step in range(3):
        held.lets_go()
        card: Any = held._card
        if step == 2:
            kept = card.block(5000 * held_memory.MIB)  # before its first update
        held.begins("cuda", rows, 4)
        held.takes()
        if step == 1:
            kept = card.block(4000 * held_memory.MIB)  # after it
        said = held.says()
        assert ("asked_in_step" in said) is (step > 0)
        assert (said["asked_since"]["card"], said.get("asked_in_step", {}).get("card")) == [(0, None), (1, 1), (0, 1)][step]
    del kept
    with pytest.raises(ValueError, match="batches of another size or with other fields"):
        held.begins("cuda", rows, 5)


class Crew:
    """In place of players_ahead.Crew: two players that hold what they are told to."""

    def __init__(self) -> None:
        self.turn, self.idle, self.why, self.ended = 1, {0: {"anon_mib": 3000}, 1: {"anon_mib": 3000}}, None, False

    def unfit(self) -> str | None:
        return self.why

    lost = unfit

    def end(self) -> None:
        self.ended = True


@pytest.fixture
def kept(monkeypatch) -> Iterator[SimpleNamespace]:
    """The job's side of a block at its seals, with a conductor that this test plays. ``began``: the generations that its players were given."""
    ours, theirs = socket.socketpair()
    began: list[int] = []
    monkeypatch.setattr(rl_run_phase, "_plays_early", lambda before, crew, g, *_: (began.append(g), setattr(crew, "turn", crew.turn + 1)))
    monkeypatch.setattr(rl_run_phase, "_Words", lambda *_: "words")
    monkeypatch.setattr(rl_run_phase.run_checks, "player_net", lambda *_: {"path": "/net"})
    monkeypatch.setattr("chess_anti_engine.simple_rl.collect.CollectSettings", lambda **_: None)
    monkeypatch.setattr(held_memory.HeldMemory, "takes", lambda self: setattr(self, "taken", {}))
    with ours, theirs:
        def block(order: str = "at_seal") -> Any:
            b: Any = rl_run_phase.Block(theirs, order)
            b.crew, b.next = Crew(), {"label": "A-2", "words": "/w"}
            return b

        yield SimpleNamespace(block=block, began=began, says=lambda **w: ours.sendall(json.dumps(w).encode() + b"\n"), ours=ours)


def _phase(g: int) -> Any:
    return SimpleNamespace(start={}, loop=Path("/loop"), line="A", g=g, collect={})


@pytest.mark.parametrize("order", run_block.STAYS)
def test_the_first_play_out_of_turn_waits_for_the_first_update_and_the_later_ones_as_the_table_says(kept, order):
    b = kept.block(order)
    for g in (1, 2, 3):
        kept.says(why=None)
        b.sealed(_phase(g))
        at_once = order == "at_seal" and g > 1
        assert kept.began == [*range(2, g + 1), *([g + 1] if at_once else [])]
        b.holds.takes()
        assert kept.began == list(range(2, g + 2))
        assert (b.ends, b.words) == (None, "words")
        b.made()
        b.words = None


@pytest.mark.parametrize("why", ["conductor", "unfit", "grown", "last"])
def test_players_that_may_not_go_on_are_ended_at_the_seal(kept, why):
    b = kept.block()
    b.holds.taken = {}
    if why == "conductor":
        kept.says(why="TB-HOLD lies beside the run")
    if why == "unfit":
        b.crew.why = "collect process 1 has ended"
    if why == "grown":
        b.held, b.crew.turn = {2: {"0": {"anon_mib": 1900}, "trainer": {"anon_mib": 1}}, 3: {"trainer": {"anon_mib": 1}}}, 4
    if why == "last":
        b.next = None
    b.sealed(_phase(4))
    assert (kept.began, b.crew.ended) == ([], True)
    assert b.ends == {"conductor": "TB-HOLD lies beside the run", "unfit": "collect process 1 has ended", "last": None,
                      "grown": "a memory limit: player 0: 1100 MiB more of the machine's memory than after the block's second generation, and 1024 are allowed"}[why]
    b.holds.takes()
    assert kept.began == []


@pytest.mark.parametrize("where", ["_plays_early", "player_net"])
@pytest.mark.parametrize("error", [RuntimeError("a player is gone"), OSError(28, "No space left on device"), ValueError("no such net")], ids=lambda e: type(e).__name__)
def test_an_error_at_the_beginning_of_early_play_ends_the_players_and_not_the_generation_that_learns(kept, monkeypatch, where, error):
    def fails(*_):
        raise error

    monkeypatch.setattr(rl_run_phase if where == "_plays_early" else rl_run_phase.run_checks, where, fails)
    b = kept.block()
    kept.says(why=None)
    b.sealed(_phase(1))
    b.holds.takes()
    assert (b.ends, b.crew.ended, b.words) == (str(error), True, None)


def test_what_the_trainer_holds_is_judged_at_the_next_seal(kept, monkeypatch):
    """After its own generation the next play has begun, which nobody throws away for that."""
    held = iter((3000, 3000, 3000 + run_block.TRAINER_MORE_MIB + 1))
    monkeypatch.setattr("chess_anti_engine.simple_rl.players_ahead.holds", lambda: {"anon_mib": next(held)})
    b = kept.block()
    for g in (1, 2, 3):
        kept.says(why=None)
        b.sealed(_phase(g))
        b.holds.takes()
        b.made()
        b.words = None
        assert b.ends is None
    b.sealed(_phase(4))
    assert b.ends is not None
    assert b.ends.startswith("a memory limit: the trainer: 2049 MiB more of the machine's memory")
    assert kept.began == [2, 3, 4]


def test_a_player_that_is_lost_beside_the_trainer_is_found_when_the_generation_is_made(kept):
    b = kept.block()
    kept.says(why=None)
    b.sealed(_phase(1))
    b.holds.takes()
    b.crew.why = "collect process 1 has ended"
    b.made()
    assert b.ends == "collect process 1 has ended"


def test_the_job_is_bound_to_its_conductor_before_anything_else(monkeypatch, tmp_path):
    """Its end also ends a job that learns, which hears nothing of the conductor for minutes."""
    def bound(pid):
        raise RuntimeError(f"bound to {pid}")

    monkeypatch.setattr("chess_anti_engine.stockfish.uci._child_reap_guard", bound)
    monkeypatch.setenv(gpu_gate.ENV_PASSED, f"{os.getppid()}:{run_block.TOOL}")
    ours, theirs = socket.socketpair()
    with ours, theirs, pytest.raises(RuntimeError, match=f"^bound to {os.getppid()}$"):
        rl_run_phase.stays(tmp_path, SimpleNamespace(), theirs.fileno())  # pyright: ignore[reportArgumentType]
