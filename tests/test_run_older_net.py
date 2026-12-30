"""A line whose players begin before their job's turn, with the net of the generation before the last (scripts/run_block.py, ``block.older_net``).

First the rules one by one, then a tiny line by the real supervisor, conductor and jobs (tests/block_tiny.py). By default three generations: undisturbed, and with a
player that is lost. The slow part breaks four generations off at every point where early play can stand, holds them, pauses them and hangs a player:

    python -m pytest -m slow tests/test_run_older_net.py
"""

from __future__ import annotations

import json
import os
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
from unittest.mock import patch

import pytest

from chess_anti_engine.simple_rl import phase_stamps
from chess_anti_engine.simple_rl.phase_stamps import phase_tables
from scripts import rl_run_phase, run_block, run_checks, run_control, run_pack, run_table
from scripts.tied_prepare import read, sha, write
from scripts.vm_control import EXIT_PAUSED
from tests import block_tiny as bt
from tests import run_tiny as rt
from tests import vp_tiny
from tests.test_run_block import BEGINS, MEETS, SEALS, STARTS, WHOLE, Jobs
from tests.test_run_block_line import LOST, _line, _loaded_ahead, _made
from tests.test_run_block_line import vp as vp

# ── The table and the net that is due ──────────────────────────────────────


def test_a_table_may_ask_for_the_older_net_only_with_players_that_load_ahead(monkeypatch):
    monkeypatch.setattr(run_table, "N_MIN", 1)
    chain, block = rt.a_chain(), {"generations": 12, "lanes": 1}
    for flags in ({}, {"players_ahead": True}, {"players_ahead": True, "older_net": False}, {"older_net": False}, {"players_ahead": True, "older_net": True},
                  {"players_ahead": True, "older_net": True, "trainer_first": True}, {"trainer_first": False}, {"trainer_holds": False},
                  {"players_ahead": True, "older_net": True, "trainer_first": True, "trainer_holds": True}):
        table = run_table.Table({**chain, "block": {**block, **flags}})
        assert table.block == {**block, **flags}  # what is left out stays out, and with it every older table's digest
        assert run_block.older_net({"block": table.block}) is flags.get("older_net", False)
        assert run_block.trainer_first({"block": table.block}) is flags.get("trainer_first", False)
        assert run_block.trainer_holds({"block": table.block}) is flags.get("trainer_holds", False)
    assert "`block.older_net`" in run_table.block({**chain, "block": {**block, "players_ahead": True, "older_net": True}})
    for flags in ({"older_net": True}, {"older_net": True, "players_ahead": False}):
        with pytest.raises(ValueError, match=r"block\.older_net needs block\.players_ahead"):
            run_table.Table({**chain, "block": {**block, **flags}})
    for value in (1, None, "yes"):
        with pytest.raises((ValueError, TypeError), match=r"block\.older_net"):
            run_table.Table({**chain, "block": {**block, "players_ahead": True, "older_net": value}})
    for flags in ({"trainer_first": True}, {"trainer_first": True, "players_ahead": True}, {"trainer_first": True, "players_ahead": True, "older_net": False}):
        with pytest.raises(ValueError, match=r"block\.trainer_first needs block\.older_net"):
            run_table.Table({**chain, "block": {**block, **flags}})
    for flags in ({"trainer_holds": True}, {"trainer_holds": True, "players_ahead": True, "older_net": True},
                  {"trainer_holds": True, "players_ahead": True, "older_net": True, "trainer_first": False}):
        with pytest.raises(ValueError, match=r"block\.trainer_holds needs block\.trainer_first"):
            run_table.Table({**chain, "block": {**block, **flags}})
    with pytest.raises((ValueError, TypeError), match=r"block\.trainer_holds"):
        run_table.Table({**chain, "block": {**block, "players_ahead": True, "older_net": True, "trainer_first": True, "trainer_holds": 1}})
    assert not run_block.older_net({})
    assert not run_block.older_net({"block": None})
    assert not run_block.trainer_holds({"block": None})


def test_the_claim_refuses_games_that_could_not_begin_early(monkeypatch):
    """The nets would be older, and no player would ever begin before its turn."""
    from chess_anti_engine.simple_rl import collect

    monkeypatch.setattr(collect, "compiled_players", lambda *_: True)
    monkeypatch.setattr(collect, "players_charge", lambda *_: {"per_proc_mib": 1000, "safety": 1.5})
    checks: Any = object.__new__(run_checks.Checks)
    kinds: list[dict[str, Any]] = [{}, {"carry_games": True}, {"start_lines": "list.jsonl", "start_share": 0.5}, {"sf_opponent_one_in": 4}]
    for older in (True, False):
        checks.t = SimpleNamespace(block={"generations": 12, "lanes": 1, "players_ahead": True, "older_net": older})
        for more in kinds:
            checks.players = lambda *_, more=more: {"A": (collect.CollectSettings(games=2, collect_procs=2, **more), Path("net"))}
            if older and more:
                with pytest.raises(ValueError, match=r"block\.older_net: only games that start at the book's openings"):
                    checks.players_ahead({}, {})
            else:
                assert checks.players_ahead({}, {})["held_mib"] == 2000
                assert checks.players_ahead({}, {})["host_gib"] == 20 + 7 + 2 * 3 + (6 if older else 0)
    checks.t = SimpleNamespace(block={"generations": 12, "lanes": 1, "players_ahead": True, "older_net": True, "trainer_first": True, "trainer_holds": True, "stays": "at_seal"})
    checks.players = lambda *_: {"A": (collect.CollectSettings(games=2, collect_procs=2), Path("net"))}
    assert checks.players_ahead({}, {})["host_gib"] == 20 + 7 + 6  # asked before each play, when the players that stay hold theirs already


def test_the_claim_charges_what_the_trainer_takes_beforehand(monkeypatch):
    """With the margin that the collect puts on its players, like the rest of the learn step."""
    from chess_anti_engine.simple_rl import collect, held_memory

    monkeypatch.setattr(collect, "compiled_players", lambda *_: True)
    monkeypatch.setattr(collect, "players_charge", lambda *_: {"per_proc_mib": 1000, "safety": 1.5})
    checks: Any = object.__new__(run_checks.Checks)
    checks.players = lambda *_: {"A": (collect.CollectSettings(games=2, collect_procs=2), Path("net"))}
    block, asks = {"generations": 12, "lanes": 1, "players_ahead": True, "older_net": True, "trainer_first": True}, []
    for more in ({}, {"trainer_holds": False}, {"trainer_holds": True}):
        checks.t = SimpleNamespace(block={**block, **more})
        asks.append(checks.players_ahead({}, {}))
    assert asks[0] == asks[1] == {**asks[2], "free_mib": 1.5 * (2 * 1000 + run_checks.LEARN_STEP_MIB)}
    assert asks[2]["free_mib"] - asks[0]["free_mib"] == 1.5 * held_memory.HELD_MIB == 2304


def test_the_generation_alone_says_which_net_plays_it():
    start: dict[str, Any] = {"bases": {"A": 40}, "block": {"generations": 12, "lanes": 1, "players_ahead": True, "older_net": True}}
    assert [run_checks.net_of(start, "A", g) for g in range(41, 46)] == [40, 40, 41, 42, 43]
    for block in (None, {"generations": 12, "lanes": 1, "players_ahead": True}, {"generations": 12, "lanes": 1, "players_ahead": True, "older_net": False}):
        assert [run_checks.net_of({**start, "block": block}, "A", g) for g in range(41, 46)] == [40, 41, 42, 43, 44]


def _sealed(loop: Path, g: int, net: str) -> None:
    train = loop / f"gen_{g:04d}/train"
    train.mkdir(parents=True)
    (train / "model_avg.pt").write_text(net)
    write(train / "manifest.json", {"outputs": {"model_avg": {"sha256": sha(train / "model_avg.pt")}}})
    write(train.parent / "phase.json", {"train_sha": sha(train / "manifest.json")})


def test_the_net_that_plays_is_the_sealed_one(tmp_path):
    start: dict[str, Any] = {"bases": {"A": 40}, "block": {"older_net": True}}
    for g in (40, 41, 42):
        _sealed(tmp_path, g, f"net {g}")
    nets = {g: tmp_path / f"gen_{g:04d}/train/model_avg.pt" for g in (40, 41, 42)}
    assert [run_checks.player_net(start, tmp_path, "A", g) for g in (41, 42, 43)] == [{"path": str(nets[g]), "sha256": sha(nets[g])} for g in (40, 40, 41)]
    nets[41].write_text("another net")
    with pytest.raises(ValueError, match=r"the average of gen_0041, which plays generation 43, is not the sealed one"):
        run_checks.player_net(start, tmp_path, "A", 43)
    manifest = nets[41].with_name("manifest.json")
    manifest.write_text(json.dumps({"outputs": {"model_avg": {"sha256": sha(nets[41])}}}))
    with pytest.raises(ValueError, match=r"the receipt of gen_0041 does not name its train manifest"):
        run_checks.player_net(start, tmp_path, "A", 43)


# ── What early play leaves behind ──────────────────────────────────────────


def _played(folder: Path, seconds: float = 0) -> Path:
    """The folder of a generation whose players have begun early, the last of them so many seconds after its job."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    run_block.begins_early(folder)
    own = folder / "collect/procs/00"
    own.mkdir(parents=True)
    (own / "games.jsonl").write_text("{}\n")
    at = read(folder / run_block.EARLY)["begun_ns"] + round(seconds * 1e9)
    os.utime(own / "games.jsonl", ns=(at, at))
    return folder


def test_only_a_folder_with_nothing_but_early_play_is_put_away(tmp_path):
    log, d = str(tmp_path / "jobs/A-7_a02_1.log"), tmp_path / "A/loop/gen_0007"
    assert run_block.puts_away(tmp_path, d, log) is None
    for name in ("collect/manifest.json", "phase.json", "invalid.json", "train"):
        _played(d)
        assert run_block.only_early(d)
        assert run_block.early_folders(tmp_path) == [d]
        (d / name).touch()
        assert not run_block.only_early(d)
        assert run_block.early_folders(tmp_path) == []
        with pytest.raises(ValueError, match="gen_0007 holds more than early play"):
            run_block.puts_away(tmp_path, d, log)
        shutil.rmtree(d)
    _played(d)
    (d / run_block.EARLY).unlink()  # its job had its turn
    assert not run_block.only_early(d)
    shutil.rmtree(d)
    _played(d, 84.25)
    assert run_block.puts_away(tmp_path, d, log) == {"seconds": 84.2, "to": "early/A-7_a02"}
    assert not d.exists()
    assert (tmp_path / "early/A-7_a02/collect/procs/00/games.jsonl").exists()
    _played(d)
    with pytest.raises(ValueError, match="A-7_a02 was put away before"):
        run_block.puts_away(tmp_path, d, log)


def test_early_play_is_never_without_its_mark(tmp_path, monkeypatch):
    """A job that is killed while it makes the folder leaves none, so a resume finds nothing that it does not know. The next one is not held up by what is there."""
    class Killed(Exception):
        pass

    def half(path: Path, _data: dict) -> None:
        path.write_text("{")
        raise Killed

    def never(*_: Any) -> None:
        raise Killed

    d = tmp_path / "A/loop/gen_0007"
    d.parent.mkdir(parents=True)
    for where, name, dies in ((run_block, "write", half), (os, "rename", never)):
        with monkeypatch.context() as m:
            m.setattr(where, name, dies)
            with pytest.raises(Killed):
                run_block.begins_early(d)
        assert not list(d.parent.glob("gen_*"))
    run_block.begins_early(d)
    assert run_block.early_folders(tmp_path) == [d]
    assert [p.name for p in d.parent.iterdir()] == ["gen_0007"]
    (d.parent / ".gen_0008.new").mkdir()  # its generation is played in its turn: nobody would make this folder again
    (d.parent / ".gen_0008.new/early.json").touch()
    assert run_block.puts_away(tmp_path, d.with_name("gen_0008"), "A-8_a01_0.log") is None
    assert [p.name for p in d.parent.iterdir()] == ["gen_0007"]
    with pytest.raises(ValueError, match="gen_0007 is there already"):
        run_block.begins_early(d)


SPEAKS = """
import json, os, socket, sys
from chess_anti_engine.simple_rl.players_ahead import writes_to
from scripts.rl_run_phase import _Words
ours, theirs = socket.socketpair()
print("the job", flush=True)
words, players = _Words(theirs), os.dup(1)
os.write(players, b"one\\ntw")
writes_to(sys.argv[1])
words.begins_the_log()
if sys.argv[2] == "used":
    words.passes_on(whole=False)
    print("the job again", flush=True)
os.write(players, b"o")
(words.passes_on if sys.argv[2] == "used" else words.quotes)()
told = [json.loads(x)["passed"] for x in ours.recv(4096).splitlines()]
assert told[-1] == os.fstat(players).st_size, told
"""


@pytest.mark.parametrize(("how", "log"), [("used", "the job\none\nthe job again\ntwo"), ("not used", "the job\nahead: one\nahead: two\n")])
def test_the_players_words_are_the_jobs_only_if_it_goes_on_with_them(tmp_path, how, log):
    """Whole lines while they play. And the conductor hears that all of it is in the log, so that it brings nothing twice."""
    to = tmp_path / "log"
    to.touch()
    with (tmp_path / "said").open("w+b") as said:
        root = Path(run_block.__file__).resolve().parents[1]
        subprocess.run([sys.executable, "-c", SPEAKS, str(to), how], check=True, stdout=said, cwd=root, env={**os.environ, "PYTHONPATH": str(root)}, timeout=120)
    assert to.read_text() == log


def test_everything_that_was_thrown_away_is_counted_once(tmp_path):
    """By a conductor or a job; by a resume, which moves what the attempt before it left; by a close; and what a job had gone on with that came to nothing."""
    for k in range(4):
        (tmp_path / f"attempts/{k:02d}.json").parent.mkdir(exist_ok=True)
        (tmp_path / f"attempts/{k:02d}.json").touch()
    _played(tmp_path / "early/A-7_a00", 30)
    _played(tmp_path / "aside/02/A/loop/gen_0008", 12.5)
    _played(tmp_path / "closed/A/loop/gen_0011", 5)
    empty = tmp_path / "early/A-9_a02"
    empty.parent.mkdir(exist_ok=True)
    run_block.begins_early(empty)  # killed before a player wrote anything
    (empty / run_block.EARLY).write_text("")  # and the host went down
    ahead = 'RUN_AHEAD {"loading_seconds": 9.0, "played_seconds": 41.5, "players": 2}\n'
    for name, said in (("jobs/A-10_a02_0.log", ahead), ("jobs/A-10_a03_0.log", ahead), ("aside/01/jobs/A-6_a00_0.log", ahead), ("jobs/A-7_a00_0.log", 'RUN_AHEAD {"why": "no"}\n')):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(said)
    assert run_block.moved_by_resume(tmp_path, 2) == [("A-8", 12.5, "aside/02/A/loop/gen_0008")]
    assert run_block.moved_by_resume(tmp_path, 1) == []
    assert run_block.thrown_away(tmp_path, {"A-10_a03_0"}) == [
        {"label": "A-6", "attempt": 0, "seconds": 41.5, "turn": True}, {"label": "A-7", "attempt": 0, "seconds": 30.0, "turn": False},
        {"label": "A-8", "attempt": 1, "seconds": 12.5, "turn": False}, {"label": "A-10", "attempt": 2, "seconds": 41.5, "turn": True},
        {"label": "A-9", "attempt": 2, "seconds": 0, "turn": False}, {"label": "A-11", "attempt": 3, "seconds": 5.0, "turn": False}]


def test_a_player_that_writes_nothing_is_silent_until_it_has_played(tmp_path):
    now, d = time.time(), tmp_path / "gen_0007"
    assert run_block.silent(d, 2, now - run_block.LOADING_S + 1, now) == {}
    assert run_block.silent(d, 2, now - run_block.LOADING_S, now) == {0: run_block.LOADING_S, 1: run_block.LOADING_S}
    for k in range(3):
        (d / f"collect/procs/{k:02d}").mkdir(parents=True)
        (d / f"collect/procs/{k:02d}/journal").touch()
        os.utime(d / f"collect/procs/{k:02d}/journal", (now - 10 - 200 * k, now - 10 - 200 * k))
    assert run_block.silent(d, 3, now - 1000, now) == {1: 210, 2: 410}
    (d / "collect/procs/02/done.json").touch()
    os.utime(d / "collect/procs/02/done.json", (now - 410, now - 410))
    assert run_block.silent(d, 3, now - 1000, now) == {1: 210}
    (d / "collect/plan.json").touch()
    os.utime(d / "collect/plan.json", (now - 400, now - 400))
    assert run_block.silent(d, 4, now, now) == {1: 210, 3: 400}  # the fourth has written nothing yet, and its job may have begun long after the play
    (d / "collect/manifest.json").touch()
    assert run_block.silent(d, 3, now - 1000, now) == {}


def _not_used(log: str) -> dict:
    """What a log says of early play that its job did not go on with."""
    said = run_block.not_used(log, "RUN")
    assert said is not None
    return said


# ── The conductor ──────────────────────────────────────────────────────────

# A job that plays before its turn, as its conductor sees it: it makes its generation's folder. At its turn it says how far it has brought its words into its log.
PLAYS = STARTS + """    os.makedirs(f'gen-{n}/collect')
    json.dump({'begun_ns': time.time_ns()}, open(f'gen-{n}/early.json', 'w'))
"""
TURN = BEGINS + """    link, said = socket.socket(fileno=int(fd)), b''
    while not said.endswith(b'\\n'):
        said += link.recv(4096) or sys.exit('nobody is there')
    kept, log = os.dup(1), os.open(json.loads(said)['log'], os.O_WRONLY | os.O_APPEND)
    words = os.pread(kept, 1 << 20, 0)
    os.dup2(log, 1)
    os.write(1, words)
    link.sendall(json.dumps({'passed': len(words)}).encode() + b'\\n')
    os.write(1, b'RUN_AHEAD {"played_seconds": 1.5, "players": 2}\\n')
    os.unlink(f'gen-{n}/early.json')
    os.write(kept, b'a player says something\\n')
"""


class Early(Jobs):
    """The bench of jobs that are started ahead, in a run with the older net."""

    def __init__(self, *a: Any, **more: Any) -> None:
        super().__init__(*a, **more)
        self.walk.si["block"]["older_net"] = True
        self.walk.plan = [{"label": f"A-{n}", "n": n} for n in range(1, len(self.says) + 1)]
        self.walk.dest, self.walk.meanwhile = lambda spec: self.run / f"gen-{spec['n']}", lambda label: None


@pytest.fixture
def early(tmp_path, monkeypatch) -> Iterator[Any]:
    made: list[Early] = []

    def make(*says: str, **more: Any) -> Early:
        made.append(Early(tmp_path / str(len(made)), monkeypatch, *says, **more))
        return made[-1]

    yield make
    for b in made:
        b.walk.end_block("the test ends")
    assert all(b.alone() for b in made)


def test_a_job_goes_on_with_its_early_play_and_its_players_words_come_after(early):
    b = early(WHOLE + MEETS, PLAYS + TURN + "print('made', os.path.exists(f'gen-{n}/early.json'))")
    assert b.makes().code == 0
    r = b.makes()
    assert (r.code, run_block.early_s(r.text, "RUN"), run_block.not_used(r.text, "RUN")) == (0, 1.5, None)
    assert r.text.splitlines()[2:] == ["gpu_gate: rl_run_phase: OK inherited", "RUN_ADMITTED", 'RUN_AHEAD {"played_seconds": 1.5, "players": 2}', "made False", "a player says something"]
    assert not (b.run / run_block.PUT_AWAY).exists()


def test_what_the_players_said_after_a_jobs_last_word_is_in_its_log_when_it_is_killed(early):
    """Their first move may be among it, and that says whether this was a failure (run_control.played)."""
    b = early(WHOLE + MEETS, PLAYS + TURN + "os.kill(os.getpid(), signal.SIGKILL)")
    assert b.makes().code == 0
    r = b.makes()
    assert (r.code, r.text.splitlines()[-1]) == (-9, "a player says something")


@pytest.mark.parametrize("how", ["lost", "held"])
def test_early_play_without_its_job_lies_aside_before_the_generation_is_played(early, capsys, how):
    """Within a block and in the next one; and the log, the supervisor and the folder say so."""
    dies = "    os.kill(os.getpid(), signal.SIGKILL)\n" if how == "lost" else "    time.sleep(60)\n"
    first = MEETS + ("" if how == "lost" else "open('../TB-HOLD', 'w').close()\n") + "ended('waits-2')"
    b = early(WHOLE + first, PLAYS + BEGINS + dies + "print('made', os.path.exists(f'gen-{n}'))")
    assert b.makes().code == 0
    if how == "held":
        b.marker.unlink()
        b.walk.end_block("TB-HOLD lies beside the run")  # as the supervisor's wait does
    assert run_block.only_early(b.run / "gen-2")
    capsys.readouterr()
    r = b.makes()
    assert (r.code, r.text.splitlines()[-1], r.place["index"]) == (0, "made False", int(how == "lost"))
    said = _not_used(r.text)
    assert said == {"why": "it was started ahead and ended with -9" if how == "lost" else "it begins a block", "seconds": 0, "to": "early/A-2_a00"}
    assert run_block.early_s(r.text, "RUN") is None
    assert run_block.only_early(b.run / "early/A-2_a00")
    assert f"A-2: 0.0 s of play before its turn are thrown away ({said['why']}): they lie in early/A-2_a00" in capsys.readouterr().out


def test_nothing_is_played_anew_while_somebody_can_still_write_there(early):
    """A process that outlives its job ends the block, and with it every process of it. The next one begins with an empty folder."""
    outlives = "    import subprocess\n    subprocess.Popen(['sleep', '600'])\n"
    b = early(WHOLE + SEALS + "there('waits-2')\nended('waits-2')", PLAYS + outlives + BEGINS + "    os.kill(os.getpid(), signal.SIGKILL)\nprint('made')")
    r = b.makes()
    assert (r.code, b.walk.block) == (0, None)  # the conductor did not go on: nothing of it is left
    assert b.alone()
    r = b.makes()
    assert (r.code, r.place["index"], _not_used(r.text)["to"]) == (0, 0, "early/A-2_a00")


@pytest.mark.parametrize("made", [0, 1])
def test_a_block_is_over_when_somebody_can_still_write_there(monkeypatch, tmp_path, made):
    """Before a further job it says so to the supervisor. At a block's beginning, where nobody can be there, the conductor fails."""
    from scripts import rl_run_block

    write(tmp_path / "start.json", {"block": {"generations": 3, "lanes": 1}})
    said: list[dict] = []
    stubs = {"require": lambda so, why: None if so or why.startswith("not started by") else pytest.fail(why), "gate": lambda *_, **__: SimpleNamespace(status="OK", readings={}), "looks": lambda *_: (None, {}),
             "writes_to": lambda _: None, "says": lambda **x: said.append(x), "plays": lambda *_: 0, "alone_again": lambda _=None: True, "cleared": lambda job, _: job["label"] != f"A-{made + 1}"}
    for name, stub in stubs.items():
        monkeypatch.setattr(rl_run_block, name, stub)
    monkeypatch.setattr(rl_run_block.vn_control, "require_supervisor", lambda *_: None)
    asked = [json.dumps({"label": f"A-{g}", "argv": [], "log": "", "folder": str(tmp_path / f"gen-{g}")}).encode() for g in (1, 2, 3)]
    monkeypatch.setattr(rl_run_block.sys, "stdin", SimpleNamespace(buffer=asked))
    monkeypatch.setattr(rl_run_block.sys, "argv", ["conductor", "--run", str(tmp_path), "--start-sha", "0" * 64])
    if made:
        assert rl_run_block.main() == 0
        assert said == [{"code": 0, "goes_on": True}, {"over": "what was started ahead has not ended"}]
    else:
        with pytest.raises(pytest.fail.Exception, match="processes are left that may still write into the generation's folder"):
            rl_run_block.main()


def test_a_conductor_clears_the_place_only_of_a_job_that_has_ended(monkeypatch, tmp_path):
    """It looks for what is left in its group whenever there is something in the folder and the job that made it does not go on."""
    from scripts import rl_run_block

    looks: list[bool] = []
    monkeypatch.setattr(rl_run_block, "alone_again", lambda: looks.append(True) or False)
    no: Any = SimpleNamespace(is_for=lambda _: False)
    goes: Any = SimpleNamespace(is_for=lambda _: True)
    job = {"folder": str(tmp_path / "gen")}
    assert [rl_run_block.its_own(job, x) for x in (None, no, goes)] == [None, None, goes]
    assert rl_run_block.cleared(job, None)
    (tmp_path / "gen").mkdir()
    assert rl_run_block.cleared(job, goes)
    assert rl_run_block.cleared({}, None)  # a run without early play names no folder
    assert looks == []
    assert not rl_run_block.cleared(job, None)
    assert looks == [True]


@pytest.mark.parametrize("ends", [True, False])
def test_a_job_that_is_lost_while_the_conductor_looks_at_the_card(monkeypatch, tmp_path, ends):
    """That look can last for two minutes. Its players may outlive it for a moment, so its play is moved aside only after a look at who is left; and if somebody is, the block is over."""
    from scripts import rl_run_block

    write(tmp_path / "start.json", {"block": {"generations": 3, "lanes": 1}})
    did: list[Any] = []

    class Lost:
        """Started ahead for A-2. It runs until the conductor looks at the card."""

        def __init__(self, _start: dict, job: dict, _log: str) -> None:
            self.job, self.why = job, None

        def is_for(self, job: dict) -> bool:
            assert job["label"] == self.job["label"]
            return "the card" not in did

        def words(self) -> bytes:
            return b""

        def ends(self, _why: str) -> None:
            pass

    def alone(after: Any = None) -> bool:
        did.append("who is left" if after is None else "nobody but the next one is left")
        return after is not None or ends

    monkeypatch.setattr(rl_run_block, "Ahead", Lost)
    monkeypatch.setattr(rl_run_block, "alone_again", alone)
    monkeypatch.setattr(rl_run_block, "require", lambda so, why: None if so or why.startswith("not started by") else pytest.fail(why))
    monkeypatch.setattr(rl_run_block, "gate", lambda *_, **__: SimpleNamespace(status="OK", readings={}))
    monkeypatch.setattr(rl_run_block, "looks", lambda *a: did.append("the card") or (None, {"waits": a[-1]}))
    monkeypatch.setattr(rl_run_block, "writes_to", lambda _: None)
    monkeypatch.setattr(rl_run_block, "says", lambda **x: did.append(x))
    monkeypatch.setattr(rl_run_block, "plays", lambda _argv, job, _after: did.append(("plays", job)) or 0)
    monkeypatch.setattr(rl_run_block.run_block, "puts_away", lambda _run, folder, _log: did.append(f"{folder.name} is moved") if folder.exists() else None)
    monkeypatch.setattr(rl_run_block.vn_control, "require_supervisor", lambda *_: None)
    (tmp_path / "gen-2").mkdir()
    jobs = [{"label": f"A-{g}", "argv": [], "log": "", "folder": str(tmp_path / f"gen-{g}")} for g in (1, 2)]
    asked = [json.dumps({**jobs[0], "next": jobs[1]}).encode(), json.dumps({**jobs[1], "next": None}).encode()]
    monkeypatch.setattr(rl_run_block.sys, "stdin", SimpleNamespace(buffer=asked))
    monkeypatch.setattr(rl_run_block.sys, "argv", ["conductor", "--run", str(tmp_path), "--start-sha", "0" * 64])
    assert rl_run_block.main() == 0
    assert did[:4] == [("plays", None), "nobody but the next one is left", {"code": 0, "goes_on": True}, "the card"]
    assert did[4:] == (["who is left", {"over": None}, "gen-2 is moved", ("plays", None), "who is left", {"code": 0, "goes_on": True}] if ends
                       else ["who is left", {"over": "what was started ahead has not ended"}])


# ── The supervisor ─────────────────────────────────────────────────────────


def _walk(run: Path, older: bool = True) -> Any:
    walk: Any = object.__new__(run_control.Run)
    walk.run, walk.si = run, {"block": {"generations": 3, "lanes": 1, "players_ahead": True, **({"older_net": True} if older else {})}}
    walk.dest = lambda spec: run / f"A/loop/gen_{spec['generation']:04d}"
    return walk


def test_a_job_finds_its_place_taken_by_everything_but_early_play(tmp_path):
    d = _played(tmp_path / "A/loop/gen_0007")
    assert not _walk(tmp_path).occupied(d)
    assert _walk(tmp_path, older=False).occupied(d)
    assert not _walk(tmp_path, older=False).occupied(tmp_path / "A/loop/gen_0008")
    (d / "collect/manifest.json").touch()
    assert _walk(tmp_path).occupied(d)


def test_a_resume_moves_early_play_aside(tmp_path):
    """Whichever generation the stop was in: that of the job that had no turn yet too."""
    (tmp_path / "attempts").mkdir()
    d = _played(tmp_path / "A/loop/gen_0008")
    _played(tmp_path / "A/loop/gen_0007")
    (tmp_path / "A/loop/gen_0007/phase.json").touch()  # this one is made
    assert run_control.Run.unfinished(tmp_path) == [d]


def test_the_log_and_the_sealed_collect_must_agree_on_the_early_play(tmp_path):
    walk, d = _walk(tmp_path), tmp_path / "A/loop/gen_0007/collect"
    d.mkdir(parents=True)
    at = {"first": "A-7", "index": 0, "conductor": 7}

    def recorded(said: dict, sealed: dict) -> dict:
        (d / "stats.json").write_text(json.dumps({"loaded_ahead": 2, **sealed}))
        walk.trace = [{"attempt": 0, "code": 0, "gpu": {"status": "OK"}}]
        log = f"RUN_BLOCK {json.dumps(at)}\nRUN_AHEAD {json.dumps({'players': 2, **said})}"
        walk.in_its_place({"kind": "generation", "label": "A-7", "generation": 7}, {"block": at}, log, True)
        return walk.trace[-1]

    assert recorded({"played_seconds": 31.5}, {"played_ahead": {"seconds": 31.5}})["played_ahead_s"] == 31.5
    assert recorded({}, {})["played_ahead_s"] is None
    for said, sealed in (({"played_seconds": 31.5}, {}), ({}, {"played_ahead": {"seconds": 31.5}}), ({"played_seconds": 31.5}, {"played_ahead": {"seconds": 30}})):
        with pytest.raises(ValueError, match="before the turn of A-7 by its log, and not by its sealed collect"):
            recorded(said, sealed)


def test_a_generation_without_early_play_must_say_why(tmp_path):
    """The line pays for the older net in every generation, and the audit counts where it got nothing for it."""
    walk, d, at = _walk(tmp_path), tmp_path / "A/loop/gen_0007/collect", {"first": "A-6", "index": 1, "conductor": 7}
    d.mkdir(parents=True)
    (d / "stats.json").write_text(json.dumps({"loaded_ahead": 2}))

    def recorded(**said: Any) -> dict:
        before = {"name": "A-6_a00_0", "attempt": 0, "code": 0, "gpu": {"status": "OK"}, "block": {"first": "A-6", "index": 0, "conductor": 7}}
        walk.trace = [before, {"name": "A-7_a00_0", "attempt": 0, "code": 0, "gpu": {"status": "OK"}}]
        log = f"RUN_BLOCK {json.dumps(at)}\nRUN_AHEAD {json.dumps({'players': 2, **said})}"
        walk.in_its_place({"kind": "generation", "label": "A-7", "generation": 7}, {"block": at}, log, True)
        return walk.trace[-1]

    assert recorded(not_early="its turn came first")["not_early"] == "its turn came first"
    with pytest.raises(ValueError, match="no player had begun before the turn of A-7, and its log does not say why"):
        recorded()


def test_early_play_that_came_to_a_generation_after_all_is_not_lost(tmp_path, monkeypatch):
    """A job that made its generation and lost its supervisor has no exit code: a resume recovers it from its output."""
    walk = _walk(tmp_path)
    walk.live, walk.ahead, walk.parallel, walk.end_block = False, None, lambda: False, lambda _: None
    walk.trace = [{"name": "A-7_a00_0", "code": -9, "recovered": None}, {"name": "A-7_a01_0", "code": None, "recovered": {"by": 2}}, {"name": "A-8_a02_0", "code": 0, "recovered": None}]
    (tmp_path / "jobs").mkdir()
    for r in walk.trace:
        (tmp_path / f"jobs/{r['name']}.log").write_text('RUN_AHEAD {"loading_seconds": 9.0, "played_seconds": 41.5, "players": 2}\n')
    monkeypatch.setattr(run_control.vp_control.Run, "finish", lambda _: {})
    assert walk.finish() == {"not_early": [], "thrown_away": [{"label": "A-7", "attempt": 0, "seconds": 41.5, "turn": True}]}


def test_a_recount_takes_only_early_play_for_nothing(tmp_path, monkeypatch):
    """A job that ended before the gate let it in has no output. Early play in its folder is none; anything else is, and then the record is wrong."""
    walk = _walk(tmp_path)
    walk.trace, walk.attempts = [], [{"aside": []}, {"aside": ["A/loop/gen_0007"]}]
    monkeypatch.setattr(run_control.vp_control.Run, "accept", lambda *_: False)
    monkeypatch.setattr(walk, "in_its_place", lambda *_: None)
    path = tmp_path / "jobs/A-7_a00_0.json"
    path.parent.mkdir()
    path.with_suffix(".log").write_text("RUN_BLOCK {}\n")
    rec = {"attempt": 0, "interrupted": run_control.NOT_PLAYED, "output": True, "complete": False}
    spec = {"label": "A-7", "generation": 7}
    d = _played(tmp_path / "aside/01/A/loop/gen_0007")
    assert walk.accept(spec, path, rec, 0, {}) is False
    (d / "train").mkdir()
    with pytest.raises(ValueError, match="a child that ended before its first move"):
        walk.accept(spec, path, rec, 0, {})


def test_a_first_move_that_a_log_only_quotes_is_not_the_jobs():
    stamp = "[simple_rl] stamp collect_first_move generation=7 mono_ns=1 wall_ns=1 pid=9 proc=0/2"
    assert run_control.played(f"something\n{stamp}\n")
    assert run_control.played(f"half a line {stamp}\n")
    assert not run_control.played(f"something\nahead: {stamp}\n")


def test_the_supervisor_names_a_silent_player_once_in_ten_minutes_and_says_when_it_goes_on(tmp_path, monkeypatch, capsys):
    """Of the job that runs, and of the next one, whose players have begun."""
    walk, clock = _walk(tmp_path), SimpleNamespace(now=time.time() + 1000)
    walk.plan = [{"label": f"A-{g}", "line": "A", "generation": g} for g in (7, 8, 9)]
    walk.CHECKS = SimpleNamespace(t=SimpleNamespace(lines={"A": SimpleNamespace(settings={"collect_procs": 1})}))
    walk.began, walk.looked, walk.silent = clock.now, 0.0, {}
    monkeypatch.setattr(run_control, "time", SimpleNamespace(time=lambda: clock.now, monotonic=lambda: clock.now))

    def after(seconds: float) -> list[str]:
        clock.now += seconds
        walk.meanwhile("A-7")
        return capsys.readouterr().out.splitlines()

    assert after(10) == []
    d = _played(tmp_path / "A/loop/gen_0008")
    os.utime(d / "collect/procs/00/games.jsonl", (clock.now, clock.now))
    assert after(run_block.SILENT_S - 1) == []
    assert after(1) == [], "it has looked just now"
    assert after(9) == ["SILENT PLAYERS: A-8: player 0 has written nothing for 129 s. Nothing is stopped for that"]
    assert after(30) == []
    os.utime(d / "collect/procs/00/games.jsonl", (clock.now, clock.now))
    assert after(6) == ["A-8: player 0 writes again, or has ended"]
    (d / run_block.EARLY).write_text(json.dumps({"begun_ns": 0, "pid": 2**22 + 1}))  # no process can have this number: that job has ended, and its turn will say so
    assert not any("A-8" in x for x in after(200))
    (d / run_block.EARLY).write_text(json.dumps({"begun_ns": 0, "pid": os.getpid()}))
    os.utime(d / "collect/procs/00/games.jsonl", (clock.now, clock.now))
    said = [x for _ in range(140) for x in after(10) if x.startswith("SILENT PLAYERS: A-8")]
    assert [int(x.split(" for ")[1].split()[0]) for x in said] == [120, 720, 1320]
    walk.si["block"].pop("older_net")
    walk.silent.clear()
    assert after(1000) == []


# ── A tiny line ────────────────────────────────────────────────────────────


def _older(vp: SimpleNamespace, at: Path, n: int, kills: tuple = (), ahead: dict[int, str] | None = None, **more: Any) -> bt.World:
    return _line(vp, at, n, n, kills, two="compiled" not in more, ahead=ahead or {}, older=True, **more)


def _nets(w: bt.World) -> None:
    """Every generation was played by the net of the one before the last, or by the base's: by its manifest, by what its players wrote into every shard, and by what
    the audit has read there."""
    for d in w.generations():
        g = int(d.name[4:])
        net = d.with_name(f"gen_{max(g - 2, w.base):04d}") / "train/model_avg.pt"
        assert read(d / "collect/manifest.json")["inputs"]["checkpoint"] == {"path": str(net), "sha256": sha(net)}
        assert run_checks.named_by_players(d / "collect") == [sha(net)]


def _control(vp: SimpleNamespace, at: Path, n: int, **more: Any) -> dict[str, str]:
    """What the same line makes when no job is started ahead of its turn, for want of memory: every generation is played by processes that start with the net."""
    w = _older(vp, at, n, **more)
    w.has(memory_gib=21, meets={})
    _made(w, [0])
    assert _loaded_ahead(w) == [0] * n
    assert _early(w) == [False] * n
    assert read(w.run / "end.json")["thrown_away"] == []
    assert _ledgers(w) == ["counted"] * n
    _nets(w)
    return w.bits()


def _ledgers(w: bt.World) -> list[str]:
    """Which way each generation's learn step read the presentations before it (simple_rl/presentation_ledger.py), by its sealed manifest and its job's log. All of them had the
    record of the generation before to carry on from, or to compare with."""
    out = []
    for d, j in zip(w.generations(), [j for j in w.jobs() if j["code"] == 0 or j["recovered"]], strict=True):
        said, before = read(d / "train/manifest.json")["ledger_read"], d.with_name(f"gen_{int(d.name[4:]) - 1:04d}") / "train/manifest.json"
        assert said == {"way": said["way"], {"carried": "from", "counted": "equals"}[said["way"]]: {"generation": int(before.parts[-3][4:]), "manifest": sha(before)}}
        assert f"ledger {json.dumps(said, sort_keys=True)}" in (w.run / f"jobs/{j['name']}.log").read_text()
        assert "ledger_read" not in (d / "train/metrics.json").read_text()
        out.append(said["way"])
    return out


def _early(w: bt.World) -> list[bool]:
    """Which sealed generations were begun before their job's turn: by the end seal, which the recount has compared with the logs and the collects."""
    return [j["played_ahead_s"] is not None for j in w.jobs() if j["code"] == 0 or j["recovered"]]


def _lost(w: bt.World) -> list[tuple[int, int, bool]]:
    """The early play that was thrown away: (generation, attempt, whether its job had had its turn)."""
    return [(int(x["label"].partition("-")[2]) - w.base, x["attempt"], x["turn"]) for x in read(w.run / "end.json")["thrown_away"]]


@pytest.fixture(scope="module")
def control(vp, tmp_path_factory) -> dict[str, str]:
    return _control(vp, tmp_path_factory.mktemp("control") / "w", 3)


@pytest.fixture(scope="module")
def whole(vp, tmp_path_factory) -> bt.World:
    """Three generations of which the last two were begun early."""
    return _made(_older(vp, tmp_path_factory.mktemp("whole") / "w", 3), [0])


def test_early_play_makes_the_bits_that_play_in_its_turn_makes(whole, control):
    assert _loaded_ahead(whole) == [0, 2, 2]
    assert _early(whole) == [False, True, True]
    assert _lost(whole) == []
    assert _ledgers(whole) == ["counted", "carried", "carried"]
    _nets(whole)
    assert whole.bits() == control
    for j in whole.jobs()[1:]:
        log = whole.run / f"jobs/{j['name']}.log"
        table, = phase_tables(log.read_bytes(), read(log.with_suffix(".json")))
        assert table.remainder_ns == 0
        assert min(first for _, first in table.procs) < 0  # a player had moved before its job's collect was asked for
    d = whole.folder(2)
    assert not (d / run_block.EARLY).exists()
    stats = read(d / "collect/stats.json")
    assert 0 < stats["played_ahead"]["seconds"] <= stats["wall_seconds"]


def _stamped(w: bt.World, k: int, phase: str) -> int:
    """When the ``k``th job of a line said this first, on the clock of the machine."""
    return min(s.mono_ns for x in (w.run / f"jobs/{w.jobs()[k]['name']}.log").read_text().splitlines() if (s := phase_stamps.parse_line(x)) is not None and s.phase == phase)


def test_players_that_wait_for_the_trainer_beside_them_make_the_same_bits(vp, control, tmp_path):
    """The trainer is held after its last update until one of their games has ended, so they play beside it whatever the machine does."""
    w = _made(_older(vp, tmp_path / "w", 3, trainer_first=True), [0])
    assert _loaded_ahead(w) == [0, 2, 2]
    assert _early(w) == [False, True, True]
    assert w.bits() == control
    for k in (1, 2):
        assert _stamped(w, k - 1, "first_update") < _stamped(w, k, "collect_first_move") < _stamped(w, k - 1, "receipt_written")


def test_a_trainer_that_holds_its_memory_makes_the_same_bits(vp, control, tmp_path):
    """It takes it in every generation, before the players beside it hear of its first update. The claim, the audit and the recount are those of a run that asks for it."""
    w = _made(_older(vp, tmp_path / "w", 3, trainer_first=True, holds=True), [0])
    assert read(w.run / "start.json")["block"]["trainer_holds"] is True
    assert _early(w) == [False, True, True]
    assert w.bits() == control
    for d, j in zip(w.generations(), w.jobs(), strict=True):
        assert read(d / "train/metrics.json")["summary"]["trainer_holds"]["asked_since"] == {"card": 0, "pinned": 0}
        said = (w.run / f"jobs/{j['name']}.log").read_text().splitlines()
        took, = (i for i, x in enumerate(said) if "the trainer holds memory for the rest of its phase" in x)
        assert took < next(i for i, x in enumerate(said) if (s := phase_stamps.parse_line(x)) is not None and s.phase == "first_update")
    health = [json.loads(x.removeprefix("health ")) for x in w.said.splitlines() if x.startswith("health ")]
    assert [x["lever"]["trainer_holds"] for x in health] == [{"asked_since": {"card": 0, "pinned": 0}}] * 3


def test_early_play_after_a_collect_that_was_sealed_beside_its_players_ends_makes_the_same_bits(vp, control, tmp_path):
    """Both together: the next players load when those before them have been seen to end, and begin after the trainer's first update. What the players say until their end
    comes into the job's log, though it does not wait for them at its seal."""
    w = _made(_older(vp, tmp_path / "w", 3, trainer_first=True, beside=True), [0])
    assert _loaded_ahead(w) == [0, 2, 2]
    assert _early(w) == [False, True, True]
    assert {k: x for k, x in w.bits().items() if not k.endswith(run_block.PLAYERS_ENDED)} == control
    assert [read(d / "collect" / run_block.PLAYERS_ENDED)["exit_codes"] for d in w.generations()] == [{"0": 0, "1": 0}] * 3
    for k in (0, 1):
        assert _stamped(w, k, "first_update") < _stamped(w, k + 1, "collect_first_move")


def test_players_that_never_hear_of_the_trainer_play_in_their_jobs_turn(vp, control, tmp_path):
    w = _older(vp, tmp_path / "w", 3, ahead={1: "loading", 2: "loading"}, trainer_first=True)
    w.has(deaf=True)
    _made(w, [0])
    assert _loaded_ahead(w) == [0, 2, 2]
    assert _early(w) == [False] * 3
    assert _ledgers(w) == ["counted"] * 3
    assert _lost(w) == []
    assert w.bits() == control
    late, jobs = "its turn came before the first update of the trainer beside it was heard of", w.jobs()
    assert read(w.run / "end.json")["not_early"] == [{"name": j["name"], "why": late} for j in jobs[1:]]
    assert w.verified()["not_early"] == {"times": 2, "why": {late: 2}}
    for j in jobs[1:]:
        gpu, = (json.loads(x.partition(" ")[2]) for x in (w.run / f"jobs/{j['name']}.log").read_text().splitlines() if x.startswith("RUN_GPU "))
        assert "not_asked" not in gpu  # nobody played yet, so the card was asked
        assert gpu["memory_used_mib"] > 0


def test_two_words_of_the_conductor_that_come_together_are_two():
    ours, theirs = socket.socketpair()
    with ours, theirs:
        ours.sendall(b'{"begin": true}\n{"log": "/its/log"}\n')
        assert rl_run_phase._hears(theirs) == {"begin": True}
        assert rl_run_phase.its_turn(theirs) == "/its/log"


def test_a_job_without_players_passes_over_the_word_to_begin():
    """The conductor says it to every job that it has started ahead."""
    ours, theirs = socket.socketpair()
    with ours, theirs:
        ours.sendall(b'{"begin": true}\n{"log": "/its/log"}\n')
        assert rl_run_phase.its_turn(theirs) == "/its/log"
        ours.sendall(b'{"begin": true}\n')
        ours.shutdown(socket.SHUT_WR)
        with pytest.raises(SystemExit, match="the conductor has ended the block"):
            rl_run_phase.its_turn(theirs)


def test_a_player_that_is_lost_while_it_loads_costs_only_the_early_play(vp, control, tmp_path):
    """With ``trainer_first``. The job hears that it may begin, has nobody who could, and goes on in its turn as a job that was started then."""
    w = _made(_older(vp, tmp_path / "w", 3, (("loading", 2, "player"),), ahead={1: "waits"}, trainer_first=True), [0])
    assert _early(w) == [False, False, True]
    assert _loaded_ahead(w)[1] == 0
    assert w.bits() == control
    said, = read(w.run / "end.json")["not_early"]
    assert said["name"] == w.jobs()[1]["name"]
    assert "ended while it loaded" in said["why"]
    assert w.jobs()[1]["code"] == 0


def _thinned(w: bt.World) -> None:
    """What the packer deletes once the next link has its copy (run_pack.Packer.thinning): the large files of all generations of the link but the last two. The averaged nets of its last
    ``NETS_KEPT`` stay for the readings. With the older net a resume of the next link needs one of them, too: the net that played the link's last generation is the third from the end."""
    own = w.generations()
    for d in own[:-2]:
        for p in [p for p in d.rglob("*") if p.is_file() and not run_pack.stays(rel := str(p.relative_to(d)))
                  and not (rel == "train/model_avg.pt" and d in own[-run_pack.NETS_KEPT:])]:
            p.unlink()


def _next(before: bt.World, vp: SimpleNamespace, table: dict, link: int, known: dict[str, dict], reading: dict | None = None) -> bt.World:
    """The link of ``table`` that goes on from the sealed one, beside it."""
    w = bt.World(before.at, vp, table, parent=before.run, link=link, known=known, reading=reading)
    if "block" in table:
        w.has(meets={str(w.base + g): f"{w.base + g + 1}-early game" for g in range(1, table["lines"]["A"]["generations"])}, meets_at="last_update")
    return w


def test_a_line_takes_the_set_at_a_change_of_link_goes_on_with_it_and_goes_back(vp, tmp_path):
    """As LQ goes on from LO (tests/test_long_line_whole_set_record.py): a link without the set, three with it, and one without it again. Each begins with the last net of the link
    before it. The second one with the set is resumed when the first one has been thinned, and the third one's lineage goes through both. No link takes a parent with a file that
    nobody knows."""
    old = rt.changed({**rt.a_chain(vp.probe, n=2), "name": "TO", "run_change": {"collect_procs": 2}}, ("lines", "A", "limits", "measured_at", "line", "collect_procs"), 2)
    (tmp_path / "w").mkdir()
    first = _made(bt.World(tmp_path / "w", vp, old), [0])
    goes_on = {**old, "base_settings": {**old["base_settings"], "collect_procs": 2}, "run_change": {}}
    goes_on = rt.changed(goes_on, ("lines", "A", "limits", "measured_at", "fork", "collect_procs"), 2)
    whole_set = {**goes_on, "name": "TQ", "parent": {"kind": "TO-01", "line": "A", "chosen_by": "continues"}, "seal_beside_ends": True,
                 "block": {"generations": 3, "lanes": 1, "players_ahead": True, "older_net": True, "trainer_first": True}}
    whole_set = rt.changed(whole_set, ("lines", "A", "generations"), 3)
    second = _made(_next(first, vp, whole_set, 1, {"TO": old}), [0])
    _nets(second)  # now: the thinning takes the shards that name the net
    third = _next(second, vp, whole_set, 2, {"TO": old})
    third.has(kills=[{"stage": "ended", "generation": third.base + 1, "who": "supervisor"}])
    assert third.does("run") == LOST, third.said[-4000:]
    _thinned(second)
    assert third.resumes() == 0, third.said[-4000:]
    assert third.verified()["seal"]
    fourth = _made(_next(third, vp, whole_set, 3, {"TO": old}), [0])
    loop, g = fourth.run / "A/loop", fourth.base + 3
    assert f"gen_{g:04d}/collect/{run_block.PLAYERS_ENDED}" in vp_tiny.inventory(loop, g)
    (stray := loop / f"gen_{g:04d}/collect/unknown.json").write_text("{}")
    with pytest.raises(ValueError, match="extra parent files"):
        vp_tiny.inventory(loop, g)
    stray.unlink()
    back = {**goes_on, "name": "TR", "parent": {"kind": "TQ-03", "line": "A", "chosen_by": "continues"}}
    last = _made(_next(fourth, vp, back, 1, {"TO": old, "TQ": whole_set}), [0])
    assert [w.base - first.base for w in (first, second, third, fourth, last)] == [0, 2, 5, 8, 11]
    _nets(third)
    _nets(fourth)
    for w in (second, third, fourth):
        assert run_block.older_net(read(w.run / "start.json"))
    assert [_lost(w) for w in (second, third, fourth)] == [[], [(2, 0, False)], []]  # what the killed supervisor's next job had begun
    assert _early(second) == _early(fourth) == [False, True, True]
    assert _ledgers(first) == _ledgers(last) == ["counted"] * 2  # the first generation of a link has the record of another link before it, copied
    assert _ledgers(second) == _ledgers(fourth) == ["counted", "carried", "carried"]
    assert _ledgers(third) == ["counted" if x is False else "carried" for x in _early(third)]
    assert "seal_beside_ends" not in (start := read(last.run / "start.json"))
    assert "block" not in start
    for w in (first, last):
        for d in w.generations():
            net = d.with_name(f"gen_{int(d.name[4:]) - 1:04d}") / "train/model_avg.pt"
            assert run_checks.named_by_players(d / "collect") == [sha(net)]


def test_every_shard_is_asked_which_net_played_it(whole, tmp_path):
    """The players' own word: not the plan's, and not one shard's for all."""
    collect = tmp_path / "collect"
    shutil.copytree(whole.folder(2) / "collect", collect)
    due, = run_checks.named_by_players(collect)
    last = sorted((collect / "shards").glob("shard_*.zarr"))[-1] / ".zattrs"
    said = read(last)
    assert said["model_sha256"] == due
    last.write_text(json.dumps({**said, "model_sha256": "f" * 64}))
    assert run_checks.named_by_players(collect) == sorted([due, "f" * 64])


def test_the_older_net_changes_the_games_from_the_second_generation_on(vp, control, tmp_path):
    """It is another recipe. The first generation of a link has the same net either way."""
    w = _made(_line(vp, tmp_path / "w", 2, 2, two=True), [0])
    now, base = w.bits(), w.base
    assert now[f"gen_{base + 1:04d}/rows"] == control[f"gen_{base + 1:04d}/rows"]
    assert now[f"gen_{base + 2:04d}/rows"] != control[f"gen_{base + 2:04d}/rows"]


def test_the_audit_refuses_every_net_but_the_one_that_was_due(whole, vp):
    """By the plan and by the players' own word, each for itself: of the first generation of the link, of the next, and of one after that; and the reverse, a run
    that did not ask for the older net."""
    known, real = {"TB": read(whole.file)["tables"]["TB"]}, run_checks.read
    with patch.object(run_table, "load", known.get), patch.object(run_table, "check_record", lambda *a: None), patch.object(run_table, "N_MIN", 1), rt.around(vp):
        checks = run_checks.of_run(whole.run)
        nets = {g: whole.run / f"A/loop/gen_{g:04d}/train/model_avg.pt" for g in range(whole.base, whole.base + 4)}
        nets[whole.base - 1] = Path(read(whole.run / "start.json")["parent"]["lines"]["A"]["loop"]) / f"gen_{whole.base - 1:04d}/train/model_avg.pt"  # the link has no copy of it
        for g in range(1, 4):
            phase = checks.phase(whole.run, "A", whole.base + g)
            due = max(whole.base + g - 2, whole.base)
            phase.collect_check()
            assert phase.collected["net"] == {"generation": due, "sha256": sha(nets[due])}
            manifest = phase.d / "collect/manifest.json"
            for other in {whole.base - 1, whole.base, whole.base + g - 1, whole.base + g} - {due}:
                planned = real(manifest)
                planned["inputs"]["checkpoint"] = {"path": str(nets[other]), "sha256": sha(nets[other])}
                with patch.object(run_checks, "read", lambda p, planned=planned, manifest=manifest: planned if Path(p) == manifest else real(p)), \
                        pytest.raises(ValueError, match=f"generation {whole.base + g} was planned with the net .* and generation {due}'s is due"):
                    phase.collect_check()
                for named in ([sha(nets[other])], sorted([sha(nets[due]), sha(nets[other])]), ["None"]):
                    with patch.object(run_checks, "named_by_players", lambda _, named=named: named), \
                            pytest.raises(ValueError, match=f"the players of generation {whole.base + g} say they played the net .* and generation {due}'s is due"):
                        phase.collect_check()
        phase = checks.phase(whole.run, "A", whole.base + 3)
        asks: Any = phase.start["block"]
        phase.start = {**phase.start, "block": {**asks, "older_net": False}}
        assert phase.actor() == {"path": str(nets[whole.base + 2]), "sha256": sha(nets[whole.base + 2])}
        with pytest.raises(ValueError, match=r"had loaded ahead|had played before"):
            phase.collect_check()
        # early play is refused by itself too: in a run without the flag whose players had loaded with the right net, and in one with it for players that had not loaded ahead
        before, stats = phase.prev / "collect/manifest.json", real(phase.d / "collect/stats.json")
        assert "played_ahead" in stats
        theirs = real(before)
        theirs["inputs"]["checkpoint"]["sha256"] = sha(nets[whole.base + 1])
        with patch.object(run_checks, "read", lambda p: theirs if Path(p) == before else real(p)), pytest.raises(ValueError, match="players had played before their job's turn"):
            phase.collect_check()
        phase = checks.phase(whole.run, "A", whole.base + 1)
        cold = real(phase.d / "collect/stats.json")
        assert "loaded_ahead" not in cold
        early = {**cold, "played_ahead": stats["played_ahead"]}
        with patch.object(run_checks, "read", lambda p: early if Path(p) == phase.d / "collect/stats.json" else real(p)), \
                pytest.raises(ValueError, match="players had played before their job's turn"):
            phase.collect_check()


def test_the_audit_knows_which_net_players_that_stay_held_before(whole, vp):
    """Those that load for a generation do it with the net that they play, which is there already. Those that have played the one before it hold the net of that one."""
    known, real = {"TB": read(whole.file)["tables"]["TB"]}, run_checks.read
    with patch.object(run_table, "load", known.get), patch.object(run_table, "check_record", lambda *a: None), patch.object(run_table, "N_MIN", 1), rt.around(vp):
        phase = run_checks.of_run(whole.run).phase(whole.run, "A", whole.base + 3)
        own, sealed = phase.d / "collect/stats.json", real(phase.d / "collect/stats.json")
        phase.collect_check()
        assert sealed["loaded_ahead"] == phase.PROCS
        due, held = phase.actor()["sha256"], real(phase.prev / "collect/manifest.json")["inputs"]["checkpoint"]["sha256"]
        assert due != held
        compared = {"file": 40, **({"programs": 30} if "forward_form" in phase.collect else {})}

        def says(plays: int, net: str) -> None:
            stats = {**sealed, "stays": {"players": phase.PROCS, "plays": plays},
                     "procs": [{**p, "loaded_ahead": {"net_sha256": net}, "stays": {"plays": plays, "compared": compared}} for p in sealed["procs"]]}
            with patch.object(run_checks, "read", lambda p: stats if Path(p) == own else real(p)):
                phase.collect_check()

        with pytest.raises(ValueError, match="stayed, which the run does not ask for"):
            says(2, held)
        asks: Any = phase.start["block"]
        phase.start = {**phase.start, "block": {**asks, "stays": "at_seal"}}
        says(1, due)
        says(2, held)
        for plays, net in ((1, held), (2, due)):
            with pytest.raises(ValueError, match="had loaded ahead, with the nets"):
                says(plays, net)


def test_a_player_that_is_lost_before_the_turn_is_noticed_and_its_generation_played_again(vp, control, tmp_path):
    """And early play by another plan than the one at the turn is never used, which the log says."""
    w = _older(vp, tmp_path / "w", 3, (("plays", 2, "player"),), ahead={1: "plays"})
    w.has(other_plan=w.base + 3)
    _made(w, [0])
    assert [len(x) for x in w.killed()] == [1]
    assert _early(w) == [False, False, False]
    assert _lost(w) == [(2, 0, False), (3, 0, False)]
    _nets(w)
    assert w.bits() == control
    second, third = ((w.run / f"jobs/{j['name']}.log").read_text() for j in w.jobs()[1:])
    said = _not_used(second)
    assert (said["why"], said["to"]) == ("it was started ahead and ended with 1", f"early/A-{w.base + 2}_a00")
    assert "ahead: collect process(es) ended while they played (process, exit code): [(1, -9)]" in second
    said = _not_used(third)
    assert said["why"] == "it was played by another plan than the one at its turn, which differs in plan.opening_cursor_before"
    for j in w.jobs():  # what the players said whose play was not used is only quoted: it is no stamp and no first move of the generation's
        log = w.run / f"jobs/{j['name']}.log"
        table, = phase_tables(log.read_bytes(), read(log.with_suffix(".json")))
        assert (table.remainder_ns, min(first for _, first in table.procs) > 0) == (0, True)
    assert "ahead: [simple_rl] stamp collect_first_move" in third
    assert f"A-{w.base + 3}: {said['seconds']} s of play before its turn are thrown away (it was played by another plan" in w.said
    assert w.verified()["thrown_away"]["times"] == 2
    moved = w.run / "early" / f"A-{w.base + 3}_a00"
    moved.rename(tmp_path / "taken away")
    assert w.does("verify", "--end-sha256", sha(w.run / "end.json")) != 0  # the accounts are made anew from what lies there


def test_a_player_that_is_lost_at_the_turn_costs_only_its_play(vp, control, tmp_path):
    """It hangs from the beginning and is killed when its job has just been told to go on: nothing is sealed of what the others played, and the job plays anew."""
    w = _older(vp, tmp_path / "w", 2, (("plays", 2, "player"), ("turn", 2, "player")), ahead={1: "plays"})
    world: dict[str, Any] = read(w.file)
    w.has(kills=[{**x, "hangs": x["stage"] == "plays"} for x in world["kills"]])
    _made(w, [0])
    hung, killed = w.killed()
    assert hung == killed
    assert _lost(w) == [(2, 0, False)]
    said = _not_used((w.run / f"jobs/{w.jobs()[1]['name']}.log").read_text())
    assert said["why"] == "collect process(es) ended while they played (process, exit code): [(1, -9)]"
    _nets(w)
    assert w.bits() == {k: x for k, x in control.items() if not k.startswith(f"gen_{w.base + 3:04d}/")}


def test_a_job_that_is_lost_when_the_mark_goes_has_said_that_it_goes_on(vp, control, tmp_path):
    """From then on nothing but its log tells that there was early play, so the log must have it first."""
    w = _made(_older(vp, tmp_path / "w", 2, (("unmarked", 2, "job"),)), [EXIT_PAUSED, 0])
    assert [len(x) for x in w.killed()] == [1]
    assert w.broken_off() == [(w.base + 2, "failed")]
    assert _lost(w) == [(2, 0, True)]
    _nets(w)
    assert w.bits() == {k: x for k, x in control.items() if not k.startswith(f"gen_{w.base + 3:04d}/")}


# ── Broken off at every point ──────────────────────────────────────────────

# (moment, generation, who is lost, the exit code of the supervisor's command or None when it goes on, the generation of the job record that says why, and its word), and
# with it what early play is thrown away. The moments of early play are block_tiny.plays'.
WAITING = (("plays", 2, "job", None, None), ("early game", 3, "conductor", EXIT_PAUSED, (2, "failed")), ("turn", 3, "job", EXIT_PAUSED, (3, run_control.NOT_PLAYED)),
           ("plays", 4, "player", None, None))
LOADING = (("loading", 2, "player", None, None), ("early game", 3, "supervisor", LOST, None), ("turn", 3, "conductor", EXIT_PAUSED, (3, run_control.NOT_PLAYED)),
           ("early game", 4, "all", LOST, None))
BESIDE = (("first_update", 1, "job", EXIT_PAUSED, (1, "failed")), ("in play", 2, "job", EXIT_PAUSED, (2, "failed")), ("gate_passed", 4, "supervisor", LOST, None))
AFTER = (("collect_played", 2, "all", LOST, None), ("collect_sealed", 3, "conductor", EXIT_PAUSED, (3, "failed")), ("receipt_written", 3, "supervisor", LOST, None))


@pytest.fixture(scope="module")
def four(vp, tmp_path_factory) -> dict[str, str]:
    return _control(vp, tmp_path_factory.mktemp("four") / "w", 4)


@pytest.mark.slow
@pytest.mark.parametrize(("kills", "ahead", "lost"), [
    (WAITING, {1: "plays", 3: "plays"}, [(2, 0, False), (3, 0, False), (3, 1, False), (4, 2, False)]),
    (LOADING, {1: "loading"}, [(3, 0, False), (3, 1, False), (4, 2, False)]),
    (BESIDE, {}, [(2, 0, False), (2, 1, True), (4, 2, True)]), (AFTER, {}, [(2, 0, True), (3, 1, True), (4, 2, False)])])
def test_early_play_and_a_loss_at_every_stage(vp, four, tmp_path, kills, ahead, lost):
    """The same nets and rows, nothing half played in them, and every early play that did not come to a generation in the accounts."""
    w = _older(vp, tmp_path / "w", 4, tuple(x[:3] for x in kills), ahead=ahead)
    _made(w, [*(code for *_, code, _record in kills if code is not None), 0])
    assert [len(x) > 0 for x in w.killed()] == [True] * len(kills)
    assert w.broken_off() == [(w.base + record[0], record[1]) for *_, record in kills if record is not None]
    _nets(w)
    assert w.bits() == four
    assert _lost(w) == lost
    assert not run_block.early_folders(w.run)


@pytest.mark.slow
def test_four_generations_with_the_compiled_net(vp, tmp_path):
    made = _control(vp, tmp_path / "c", 4, compiled=True)
    w = _made(_older(vp, tmp_path / "w", 4, compiled=True), [0])
    assert _early(w) == [False, True, True, True]
    _nets(w)
    assert w.bits() == made


@pytest.mark.slow
def test_a_hold_a_pause_and_a_player_that_hangs(vp, four, tmp_path):
    """A hold ends early play at once, and the generation before it comes to its end. A pause ends both. A player that hangs is named while its job has no turn yet,
    and after it; nothing is stopped, and when it goes on nothing has happened."""
    w = _older(vp, tmp_path / "w", 4, (("plays", 4, "player"),))
    marker, held = w.run.parent / "TB-HOLD", w.met(f"{w.base + 2}-held")
    kills = [{**x, "hangs": True} for x in read(w.file)["kills"]]
    w.has(kills=kills, silent_s=3, meets={**read(w.file)["meets"], str(w.base + 1): held.name.removeprefix("met-"), str(w.base + 3): f"{w.base + 4}-silent"})

    def playing(g: int) -> list[int]:
        w.until(lambda: w.met(f"{w.base + g}-early game").exists(), run)
        return list(read(w.met(f"{w.base + g}-early game")))

    run = w.begins("run")
    pids = playing(2)
    assert set(pids[:1]) <= set(bt.left(w.run))
    marker.touch()
    w.until(lambda: not set(pids) & set(bt.left(w.run)), run)
    assert not (w.folder(1) / "phase.json").exists()
    assert run_block.only_early(w.folder(2))
    held.touch()
    w.until(lambda: "the block is over after 1 of at most 4 generations: TB-HOLD lies beside the run" in w.said, run)
    assert (w.folder(1) / "phase.json").exists()
    w.until(lambda: not bt.left(w.run), run)  # the reason is said before anything is ended
    marker.unlink()
    playing(3)
    (w.run / "PAUSE").touch()
    assert w.waits(run) == EXIT_PAUSED
    assert not bt.left(w.run)
    (w.run / "PAUSE").unlink()
    run = w.begins("resume", "--start-sha256", sha(w.run / "start.json"))
    silent = f"SILENT PLAYERS: A-{w.base + 4}: player 1 has written nothing for"
    w.until(lambda: silent in w.said, run)
    assert not (w.folder(3) / "phase.json").exists()  # its job has had no turn yet
    w.met(f"{w.base + 4}-silent").touch()
    w.until(lambda: any("RUN_AHEAD" in p.read_text() for p in (w.run / "jobs").glob(f"A-{w.base + 4}_*.log")), run)
    time.sleep(2)
    assert run.poll() is None
    (hangs,), = w.killed()
    os.kill(hangs, signal.SIGCONT)
    assert w.waits(run) == 0
    assert f"A-{w.base + 4}: player 1 writes again, or has ended" in w.said
    assert f"A-{w.base + 3}: " in next(x for x in w.said.splitlines() if "(the attempt before this one was broken off): they lie in aside/01/A/loop/" in x)
    assert w.verified()["seal"]
    assert _early(w)[-1]
    assert _lost(w)[:2] == [(2, 0, False), (3, 0, False)]
    _nets(w)
    assert w.bits() == four

