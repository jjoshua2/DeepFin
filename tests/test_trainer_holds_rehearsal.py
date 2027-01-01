"""The whole of card test 1 of the trainer that holds its memory, on the CPU, with a line of the smallest size, real learn steps and real players: it comes to its end by itself, and at
once when it has to stop. Its rule and its record are in tests/test_trainer_holds_record.py."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.test_catch_up_record import _load
from tests.test_trainer_holds_record import SHORT

REPO = Path(__file__).resolve().parents[1]
# The test's program, not a record: a pull request that changes only .md records cannot break these tests, so they are not among scripts/validate.py's RECORD_TESTS.
TOOL = REPO / "docs" / "experiments" / "source" / "2026-12-28-trainer-holds-its-memory" / "holdtest.py.txt"


@pytest.fixture(scope="module")
def tool() -> Any:
    return _load("holdtest", TOOL)


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory, tool: Any) -> Path:
    """Three generations of a line of the smallest size, played and learned by its own programs, and the inputs that the tool makes of the last two. Learned with one thread, as the tool's
    processes learn: some processors round differently with two."""
    import torch

    from chess_anti_engine.simple_rl import collect
    from chess_anti_engine.simple_rl.learn import TrainSettings, train_generation
    from tests.simple_rl_helpers import quiet_stockfish, save_tiny_checkpoint
    from tests.test_simple_rl_collect_procs import _openings

    at = tmp_path_factory.mktemp("line")
    loop, before, book = at / "loop", None, _openings(at)
    (loop / "gen_0000").mkdir(parents=True)
    net = save_tiny_checkpoint(loop / "gen_0000/model.pt")
    play = collect.CollectSettings(device="cpu", games=16, concurrency=4, sims=8, max_plies=60, rows_per_shard=200, book_mix=(1.0,), collect_procs=2, seed=5, sf_labels=False)
    learn = TrainSettings(device="cpu", batch_size=16, presentations=2, holdout_frac=0.1, seed=3, lr=1e-3, optimizer_state="continue", weight_average="ema", value_game_weighting="sqrt",
                          trunk_grad_probe=True, probe_rows=16, snapshot_updates=(3,))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    for g in (1, 2, 3):
        gen = loop / f"gen_{g:04d}"
        with pytest.MonkeyPatch.context() as m:
            m.setattr(collect, "_open_stockfish", quiet_stockfish)
            collect.collect_generation(gen_dir=gen / "collect", generation=g, checkpoint=net, train_jsonl=book, settings=play)
        train_generation(run_dir=loop, generation=g, init_checkpoint=before or net, prev_trainer_checkpoint=before, settings=learn, previous_first=True)
        (gen / "phase.json").write_text("{}")
        before, net = gen / "train/model.pt", gen / "train/model_avg.pt"
    torch.set_num_threads(threads)
    (loop / "forward-cache").mkdir()
    (loop / "forward-cache/filled.json").write_text("{}")
    args = at / "loop.arg"
    args.write_text(f"--loop\n{loop}\n")
    assert tool.main(["make", "--to", str(at / "inputs"), "--rate", "1000", "--from-disk", f"@{args}"]) == 0
    theirs = at / "inputs/players/manifest.json"
    many = json.loads(theirs.read_text())
    # These games are over in a second. And no shard is written: its commit waits until the disk has everything, for longer than a learn step of the smallest size lasts, and a player that
    # waits is not at work.
    many["config"]["settings"].update(games=400, rows_per_shard=10**6)
    theirs.write_text(json.dumps(many))
    return at / "inputs"


def test_the_inputs_give_the_batches_that_the_record_names(made: Path, tool: Any, tmp_path: Path) -> None:
    from chess_anti_engine.simple_rl.learn import TrainSettings

    known = json.loads((made / "known.json").read_text())
    assert (known["generation"], known["players"]) == (3, 2)
    with np.load(made / "whole/gen_0002/train/presented.npz") as z:
        assert set(z["gen"]) == {2}  # which has shown rows of generation 1 as well
    for name in ("short-490", *SHORT, "whole"):
        batches = tool.planned(tool.place(tmp_path / name, made, 3), 3, TrainSettings(**known["settings"]))
        assert batches[:12] == [16] * 12
        assert len(batches) == (known["updates"] if name == "whole" else 13)
        assert name == "whole" or batches[-1] == max(1, int(name[-3:]) * 16 // 512), name


@pytest.fixture
def starts(made: Path) -> Iterator[Any]:
    """Starts the test with the record's command. What a test leaves behind when it fails ends with its conductor, so that nobody goes on computing."""
    begun: list[subprocess.Popen[bytes]] = []

    def start(out: Path, *more: str) -> subprocess.Popen[bytes]:
        argv = ["setsid", "--wait", sys.executable, "-B", str(TOOL), "run", "--inputs", str(made), "--out", str(out), "--code", str(REPO), "--device", "cpu", "--scale", "0.1", "--least-gib", "1", *more]
        # torch follows MKL_NUM_THREADS before OMP_NUM_THREADS
        begun.append(subprocess.Popen(argv, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT))
        return begun[-1]

    yield start
    for p in begun:
        with p:
            p.kill()  # nothing, when it has ended


def _until(p: subprocess.Popen[bytes], done: Any, seconds: float = 240) -> None:
    last = time.monotonic() + seconds
    while not done():
        assert p.poll() is None, p.communicate()[0].decode()
        assert time.monotonic() < last
        time.sleep(0.05)


def test_a_rehearsal_with_real_learn_steps_and_real_players(starts: Any, made: Path, tmp_path: Path, tool: Any) -> None:
    def state() -> dict[Path, tuple[int, int]]:
        return {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in made.rglob("*") if p.is_file()}

    out, before = tmp_path / "run", state()
    p = starts(out)
    said = p.communicate(timeout=400)[0].decode()
    print(*((out / f"logs/{x}.log").read_text()[-3000:] for x in ("trainer", "players")), said, sep="\n")  # pytest shows it when something fails
    assert p.returncode == 0
    assert said.splitlines()[-1].split(" ", 2)[2].startswith("GO ON -> ")
    d = json.loads((out / "decision.json").read_text())
    assert (d["same_net"], d["why"], d["left"], d["players_at_rest"]) == (True, None, [], "LET THROUGH")
    assert [s["step"] for s in d["steps"]] == ["short-490", *SHORT, "whole"]
    assert [s["last"] for s in d["steps"]][:-1] == [max(1, n * 16 // 512) for n in (490, 15, 110, 180, 300, 400, 510)]
    assert (out / "logs/trainer.log").read_text().count("the trainer holds memory for the rest of its phase") == 1
    assert [x["new"] for x in d["purpose"]] == [1] * 6
    reserve = d["steps"][0]["parts"]["rebuild"]
    assert reserve["pinned"] >= d["steps"][0]["holds"]["pinned_blocks"]  # torch's counts are read at every update and stamp
    assert reserve["card"] > 8
    assert (out / "logs/stacks.log").read_text().count("-- after first_update at ") == 8
    assert all(s["resident_mib"] > 100 for s in d["steps"])
    assert tool.of_session(p.pid) == []
    assert state() == before  # so the same command can be given again


def _trainer(tool: Any, out: Path, p: subprocess.Popen[bytes]) -> int:
    pid = next(r["pid"] for r in tool.said(out) if r["what"] == "starts")  # it is the first that is started
    assert os.getsid(pid) == p.pid
    return pid


def test_a_trainer_that_stands_is_seen_and_the_players_rest_for_it_and_play_on(starts: Any, tmp_path: Path, tool: Any) -> None:
    """It is stopped from outside, in its first learn step beside players. Then its first thread does not run, as in the graphics driver, and it cannot tell."""
    out = tmp_path / "run"
    p = starts(out)
    _until(p, lambda: (out / "go").exists() and sum(r["what"] == "mark" and r["name"] == "first_update" for r in tool.said(out)) == 2)
    trainer = _trainer(tool, out, p)
    os.kill(trainer, signal.SIGSTOP)
    _until(p, lambda: any(r["what"] == "break" and r["at"] == "all rest" for r in tool.said(out)), 60)
    os.kill(trainer, signal.SIGCONT)
    said = p.communicate(timeout=400)[0].decode()
    print(*((out / f"logs/{x}.log").read_text()[-3000:] for x in ("trainer", "players")), said, sep="\n")
    d = json.loads((out / "decision.json").read_text())
    assert (d["word"], d["breaks"], d["left"]) == ("GO ON", 1, [])  # which it is only if the players were at work beside every learn step
    assert [(s["step"], s["done"]) for s in d["steps"]] == [(name, True) for name in ("short-490", *SHORT, "whole")]
    assert 6 <= sum(x["waits"] for x in d["steps"][1]["parts"].values()) < 30


STOPS = {"marker": "the owner's marker has changed", "hold": "HOLD was laid", "own_hold": "HOLD was laid", "signal": "signal 15", "trainer": "the trainer ended with -9", "memory": "GiB of the machine's memory are left",
         "minutes": "minutes are over", "stands": "a request was not answered beside players at rest either"}


@pytest.mark.parametrize("how", STOPS)
def test_it_ends_at_once_when_it_has_to(starts: Any, tmp_path: Path, tool: Any, how: str) -> None:
    """With nobody left and no word. When the owner begins to play, the trainer and the players are at work, and when the trainer stands for good. In the other cases it has just begun."""
    out, marker = tmp_path / "run", tmp_path / "MARKER"
    hold = (out if how == "own_hold" else tmp_path) / "HOLD"
    marker.touch()
    p = starts(out, "--marker", str(marker), "--was", tool.mark_of(str(marker)), *([] if how == "own_hold" else ["--hold", str(hold)]), *{"memory": ["--least-gib", "1e6"], "minutes": ["--minutes", "0.05"]}.get(how, []))
    begun = time.monotonic()
    if how not in ("memory", "minutes"):
        _until(p, (out / "go").exists if how in ("marker", "stands") else lambda: (out / "steps.jsonl").exists() and any(r["what"] == "starts" for r in tool.said(out)))
        begun = time.monotonic()
        assert tool.of_session(p.pid)
        if how == "marker":
            os.utime(marker)  # the owner's program touches one that lies there already
        elif how.endswith("hold"):
            hold.touch()
        elif how == "signal":
            os.kill(p.pid, signal.SIGTERM)
        else:
            os.kill(_trainer(tool, out, p), signal.SIGKILL if how == "trainer" else signal.SIGSTOP)
    said = p.communicate(timeout=60)[0].decode()
    assert time.monotonic() - begun < (30 if how == "stands" else 15)  # it stands for 6 s beside players at work, and for 6 s beside players at rest
    assert p.returncode == 1
    assert "nobody of the test is left, and the card is free" in said
    assert STOPS[how] in said
    assert said.splitlines()[-1].split(" ", 2)[2].startswith("UNREAD"), said
    assert tool.of_session(p.pid) == []


def test_its_processes_end_when_the_conductor_is_killed(starts: Any, tmp_path: Path, tool: Any) -> None:
    p = starts(tmp_path / "run")
    _until(p, (tmp_path / "run/go").exists)
    assert len(tool.of_session(p.pid)) >= 3
    p.kill()
    p.wait()
    last = time.monotonic() + 10
    while tool.of_session(p.pid) and time.monotonic() < last:
        time.sleep(0.05)
    assert tool.of_session(p.pid) == []


def test_its_processes_end_by_timers_of_their_own_beside_a_conductor_that_is_stopped(starts: Any, tmp_path: Path, tool: Any) -> None:
    """Five seconds after the last moment of the test."""
    out = tmp_path / "run"
    p = starts(out, "--minutes", "0.1")
    _until(p, lambda: (out / "steps.jsonl").exists() and tool.of_session(p.pid))
    os.kill(p.pid, signal.SIGSTOP)
    last = time.monotonic() + 40
    while (there := tool.of_session(p.pid)) and time.monotonic() < last:
        time.sleep(0.05)
    os.kill(p.pid, signal.SIGCONT)
    assert there == []
    assert "the trainer ended with -14" in p.communicate(timeout=60)[0].decode()  # SIGALRM: neither the conductor nor a fault of its own


HANGS = """
import sys, time
from pathlib import Path
from tests.test_catch_up_record import _load

tool = _load("holdtest", Path(sys.argv[1]))
tool.END_S = 0.2
tool.Conductor.goes = lambda _: time.sleep(60)
tool.main(sys.argv[2:])
"""


def test_a_conductor_that_hangs_ends_by_a_timer_too(made: Path, tmp_path: Path) -> None:
    argv = [sys.executable, "-c", HANGS, str(TOOL), "run", "--inputs", str(made), "--out", str(tmp_path / "run"), "--code", str(REPO), "--device", "cpu", "--minutes", "0.01"]
    p = subprocess.run(argv, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)}, start_new_session=True, capture_output=True, text=True, check=False, timeout=50)
    assert p.returncode == -signal.SIGALRM, p.stderr


GATE = """
import os

ENV_PASSED = "CAE_STAND_IN_PASSED"


def require_gpu_idle(tool):
    print("asked for", tool, flush=True)
    if os.path.exists("busy"):
        raise SystemExit(8)
    os.environ[ENV_PASSED] = "yes"
"""
JOB = """
import os

raise SystemExit(f"the trainer began with {({k: x for k, x in os.environ.items() if k.startswith('CAE_')})}")
"""


@pytest.mark.parametrize("busy", [True, False])
def test_nobody_begins_before_the_gpu_gate_has_let_the_test_through(made: Path, tmp_path: Path, busy: bool) -> None:
    """The gate here is a stand-in that asks no card. It lies in a folder of code that has nothing with which one could compute, so the trainer ends at once whatever the tool does."""
    out, code = tmp_path / "run", tmp_path / "code"
    for name, text in (("__init__", ""), ("utils/__init__", ""), ("utils/gpu_gate", GATE), ("simple_rl/__init__", JOB)):
        file = code / f"chess_anti_engine/{name}.py"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
    if busy:
        (code / "busy").touch()
    p = subprocess.run(["setsid", "--wait", sys.executable, "-B", str(TOOL), "run", "--inputs", str(made), "--out", str(out), "--code", str(code), "--least-gib", "1"], cwd=code,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "CAE_OF_THIS_SHELL": "1"}, capture_output=True, text=True, check=False, timeout=60)
    assert p.stdout.count("asked for trainer_holds") == 1
    assert p.returncode == 1
    assert p.stdout.splitlines()[-1].split(" ", 2)[2].startswith("UNREAD")
    if busy:
        assert "the GPU gate: 8" in p.stdout
        assert not list((out / "logs").iterdir())
    else:  # and the trainer hears of that, but of no setting of this shell
        assert "the trainer ended with 1" in p.stdout
        assert (out / "logs/trainer.log").read_text() == "the trainer began with {'CAE_STAND_IN_PASSED': 'yes'}\n"


def test_it_starts_only_as_the_first_process_of_a_session(tmp_path: Path) -> None:
    """Whatever it starts is in its session, and that is how it finds them all at its end."""
    p = subprocess.run([sys.executable, "-B", str(TOOL), "run", "--inputs", "none", "--out", str(tmp_path / "run"), "--code", str(REPO), "--device", "cpu"], capture_output=True, text=True, check=False)
    assert p.returncode == 1
    assert "not started: it has to be the first process of a session of its own (setsid" in p.stderr
    assert not (tmp_path / "run").exists()


def test_it_ends_its_own_session_and_nobody_else(tool: Any) -> None:
    starts = "import subprocess, time; [subprocess.Popen(['sleep', '60']) for _ in range(2)]; print('there', flush=True); time.sleep(60)"
    with subprocess.Popen(["sleep", "60"]) as other, subprocess.Popen([sys.executable, "-c", starts], stdout=subprocess.PIPE, start_new_session=True) as first:
        assert first.stdout is not None
        first.stdout.readline()
        try:
            assert len(tool.of_session(first.pid)) == 2
            assert tool.ends_all(first.pid, 10) == []
            assert (first.poll(), other.poll()) == (None, None)
        finally:
            first.kill()
            other.kill()


LEAVES = "import ctypes, threading, time; threading.Thread(target=time.sleep, args=(3,)).start(); ctypes.CDLL(None).syscall(60, 0)"  # exit, of this thread only (x86-64)


def test_a_process_is_there_until_its_last_thread_has_ended(tool: Any) -> None:
    """The first one may be gone while another still gives the card's memory back. So nobody says too early that the card is free."""
    starts = f"import subprocess, sys; p = subprocess.Popen([sys.executable, '-c', {LEAVES!r}]); print(p.pid, flush=True); p.wait()"
    with subprocess.Popen([sys.executable, "-c", starts], stdout=subprocess.PIPE, start_new_session=True) as first:
        assert first.stdout is not None
        leaves, last = int(first.stdout.readline()), time.monotonic() + 30
        while Path(f"/proc/{leaves}/stat").read_text().rpartition(")")[2].split()[0] != "Z" and time.monotonic() < last:
            time.sleep(0.01)
        assert tool.of_session(first.pid) == [leaves]
        assert first.wait(30) == 0
        assert tool.of_session(first.pid) == []


WAITS = """
import threading, time

def works(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        pass

works(1)
for _ in range(100):
    time.sleep(0.01)  # looks again and again
threading.Thread(target=works, args=(1.4,)).start()
time.sleep(1.5)  # stands, though its process computes
works(1)
"""


def test_a_process_that_waits_is_told_from_one_that_works(tool: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tool, "STAND", 0.5)
    with subprocess.Popen([sys.executable, "-c", WAITS]) as p:
        stands = tool.Stands(p.pid, begun := time.monotonic())
        while p.poll() is None:
            stands.look(time.monotonic())
            time.sleep(0.05)
    assert len(stands.were) == 1
    a, b, where = stands.were[0]
    assert 1.2 < b - a < 1.8
    assert "sleep" in where or where == "0"  # nought where the kernel does not say it
    assert a - begun > 1.8
