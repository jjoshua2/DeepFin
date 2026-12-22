"""``--slots`` and ``--wall-limit-s`` of the UCI-vs-UCI harness, on real games between scripted engine processes.

The scripted engine's move is a function of the position alone, so a match has one right set of files. With several
slots the games finish in another order; everything the harness writes must still be what one slot writes.

No process started here names the harness on its command line (``_run_from_file.py``), and the scripted engine runs from
a copy with a plain name, so these tests may run beside a live GPU run.
"""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import chess
import pytest

from tests.script_loading import load_script_module

ROOT = Path(__file__).resolve().parent.parent
FAKE = ROOT / "tests" / "_fake_uci_engine.py"
HARNESS = ROOT / "scripts" / "match_vs_uci.py"
RUNNER = ROOT / "tests" / "_run_from_file.py"
ENV = {**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
TIMES = ("elapsed_s", "engine_time_s")


def _module() -> Any:
    return load_script_module("match_vs_uci.py", "uci_harness_slots_test")


def _roots(n: int) -> list[str]:
    """The FENs after the first ``n`` of White's twenty opening moves: ``n`` distinct openings."""
    out = []
    for move in sorted(chess.Board().legal_moves, key=chess.Move.uci)[:n]:
        board = chess.Board()
        board.push(move)
        out.append(board.fen())
    return out


def _spec(folder: Path, *args: str) -> str:
    player = folder / "player.py"
    if not player.exists():
        shutil.copyfile(FAKE, player)
    return " ".join([sys.executable, str(player), *args, "--device", "cpu"])


def _harness(out: Path, arguments: list[str]) -> list[str]:
    """The command that runs the harness with these arguments."""
    listed = out / "arguments.json"
    listed.write_text(json.dumps([str(HARNESS), *arguments]))
    return [sys.executable, "-u", str(RUNNER), str(listed)]


def _slow(roots: list[str], seconds: dict[int, float]) -> list[str]:
    return [x for k, s in seconds.items() for x in ("--slow-root", f"{roots[k].split()[0]}:{s}")]


def _command(
    out: Path, pairs: int, *extra: str, a: list[str] | None = None, b: list[str] | None = None, max_plies: int = 120,
) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    book = out.parent / f"book_{pairs}.epd"
    book.write_text("\n".join(_roots(pairs)) + "\n")
    return _harness(out, [
        "--engine-a", _spec(out.parent, "--mode", "greedy", "--seed", "0", "--info-string", "a", *(a or [])),
        "--engine-b", _spec(out.parent, "--mode", "greedy", "--seed", "1", "--info-string", "b", *(b or [])),
        "--label-a", "red", "--label-b", "blue", "--games", str(2 * pairs), "--nodes", "10",
        "--max-plies", str(max_plies), "--openings", str(book), "--games-out", str(out / "games.jsonl"),
        "--pgn-out", str(out / "match.pgn"), "--move-log-out", str(out / "moves.csv"),
        "--info-log-out", str(out / "info.jsonl"), *extra,
    ])


def _run(command: list[str], out: Path, **env: str) -> subprocess.CompletedProcess[str]:
    """Run the harness with its output in ``out/match.log``, both streams, as the launchers do."""
    with (out / "match.log").open("a") as log:
        return subprocess.run(command, cwd=out, env={**ENV, **env}, stdout=log, stderr=subprocess.STDOUT, text=True, timeout=240,
                              check=False)


def _log(out: Path) -> str:
    return (out / "match.log").read_text()


def _games(out: Path) -> list[dict[str, Any]]:
    return [r for r in map(json.loads, (out / "games.jsonl").read_text().splitlines()) if r["kind"] == "game"]


def _header(out: Path) -> dict[str, Any]:
    return json.loads((out / "games.jsonl").read_text().splitlines()[0])


def _content(out: Path) -> dict[str, Any]:
    """Everything the match wrote, without what names a time, a process or a slot."""
    with (out / "moves.csv").open(newline="") as fh:
        moves = [{k: v for k, v in r.items() if k not in TIMES} for r in csv.DictReader(fh)]
    info = [json.loads(x) for x in (out / "info.jsonl").read_text().splitlines()]
    text = _log(out)
    lines = [re.sub(r"\s+\(\d+s\)$", "", x) for x in text.splitlines() if x.startswith("[game ")]
    summary = text[text.index("[match] red (A) vs blue (B):"):] if "[match] red (A)" in text else ""
    return {
        "pgn": (out / "match.pgn").read_text(),
        "moves": moves,
        # The string ends with the process's own go count, which depends on the games it played before.
        "info": [{**r, "string": r["string"].rsplit(" ", 1)[0]} for r in info],
        "games": [{k: v for k, v in g.items() if k not in ("ts", "duration_s", "slot")} for g in _games(out)],
        "game_lines": lines,
        "summary": summary,
    }


def _pids(out: Path) -> list[int]:
    return [int(x) for x in re.findall(r"^\[match\] slot \d+ [AB] pid (\d+)$", _log(out), re.MULTILINE)]


def _alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    return state != "Z"


def _all_gone(pids: list[int], timeout_s: float = 20.0) -> bool:
    end = time.monotonic() + timeout_s
    while any(map(_alive, pids)):
        if time.monotonic() >= end:
            return False
        time.sleep(0.05)
    return True


def test_slots_write_what_one_slot_writes_although_the_games_end_in_another_order(tmp_path: Path) -> None:
    pairs = 7
    roots = _roots(pairs)
    # The first pair outlasts several others, so later pairs wait for it.
    slow = _slow(roots, {0: 0.03, 4: 0.01})
    one, many = tmp_path / "one", tmp_path / "many"
    assert _run(_command(one, pairs, a=slow), one).returncode == 0, _log(one)
    assert _run(_command(many, pairs, "--slots", "3", a=slow), many).returncode == 0, _log(many)

    want, got = _content(one), _content(many)
    assert [g["game_index"] for g in want["games"]] == list(range(2 * pairs))
    assert len({m["move"] for m in want["moves"]}) > 20, "the games must differ for this to say anything"
    for part in want:
        assert got[part] == want[part], part
    assert re.search(r"Score 95% CI: \[0", want["summary"]), "the results must differ too"

    games = _games(many)
    slot_of = [g["slot"] for g in games]
    assert slot_of[::2] == slot_of[1::2], "a pair is played in one slot"
    assert set(slot_of) == {1, 2, 3}
    # Pair 0 was still being played while its successors started and ended in the other slots.
    assert slot_of.count(slot_of[0]) < 2 * pairs // 3
    pids = _pids(many)
    assert len(pids) == len(set(pids)) == 6
    assert _all_gone(pids)

    # One slot says nothing about slots: its log, header and rows are what they were before the option existed.
    assert "[match] slot" not in _log(one)
    assert "slots" not in _header(one)["settings"]
    assert all("slot" not in g for g in _games(one))
    assert _header(many)["settings"]["slots"] == 3
    assert {k: v for k, v in _header(many)["settings"].items() if k != "slots"} == _header(one)["settings"]


def test_a_one_slot_log_is_not_continued_by_several_slots(tmp_path: Path) -> None:
    out = tmp_path / "one"
    assert _run(_command(out, 2), out).returncode == 0
    before = (out / "games.jsonl").read_bytes()
    assert _run(_command(out, 2, "--slots", "2", "--resume"), out).returncode != 0
    assert "slots" in _log(out)
    assert (out / "games.jsonl").read_bytes() == before


@pytest.mark.parametrize(("budget", "reason"), [
    (["--clock-base-ms", "1000"], "fixed nodes for BOTH seats"),
    (["--time-ms", "50"], "fixed nodes for BOTH seats"),
    (["--nodes-a", "10"], "fixed nodes for BOTH seats"),
    (["--nodes-b", "10", "--time-ms-a", "50"], "fixed nodes for BOTH seats"),
    (["--nodes", "10", "--enforce-nodes"], "--enforce-nodes"),
    (["--nodes", "10", "--enforce-nodes-b"], "--enforce-nodes"),
    (["--nodes", "10", "--slots", "5"], "more than the 4 opening pair(s)"),
])
def test_slots_are_refused_where_a_move_depends_on_time(tmp_path: Path, budget: list[str], reason: str) -> None:
    command = _harness(tmp_path, [
        "--engine-a", _spec(tmp_path), "--engine-b", _spec(tmp_path), "--games", "8",
        "--games-out", str(tmp_path / "games.jsonl"), "--slots", "2", *budget,
    ])
    done = subprocess.run(command, cwd=tmp_path, env=ENV, capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 1
    assert reason in done.stderr
    assert "opening A" not in done.stdout
    assert not (tmp_path / "games.jsonl").exists()


@pytest.mark.parametrize(("slots", "pairs"), [(1, 4), (3, 20)])
def test_at_the_wall_limit_the_started_pairs_are_finished_however_long_they_are(
    tmp_path: Path, slots: int, pairs: int,
) -> None:
    """The longest pair is under way when the limit passes. It counts, and so does every pair before the last one started."""
    roots = _roots(pairs)
    seconds = dict.fromkeys(range(pairs), 0.004) | {0: 0.08}
    out = tmp_path / "limited"
    done = _run(_command(out, pairs, "--slots", str(slots), "--wall-limit-s", "2.5", a=_slow(roots, seconds)), out)
    module = _module()
    assert done.returncode == module.WALL_LIMIT_RC == 3, _log(out)

    games = _games(out)
    played = len(games) // 2
    assert [g["game_index"] for g in games] == list(range(2 * played))
    assert 0 < played < pairs
    # The limit passes in the first pair's first game, so its second game is started after the limit.
    assert games[0]["duration_s"] > 2.5
    if slots > 1:
        assert played > slots, "short pairs must have been finished beside it"
    assert f"[match] WALL LIMIT of 2.5s reached: {played} of {pairs} opening pairs played." in _log(out)

    # The figures are those of the pairs played, as a reader of the game log computes them.
    points = [g["score_a"] for g in games]
    assert f"  A score  : {sum(points) / len(points):.3f}" in _log(out)
    printed = re.findall(r"Score 95% CI: (.*)", _log(out))
    interval = module._score_ci(points)
    if slots > 1:
        assert interval is not None
        assert printed == [f"[{interval[0]:.3f}, {interval[1]:.3f}]"]
    assert _header(out)["info"]["wall_limit_s"] == 2.5

    # The rest can be played later, and the whole is the match without a limit.
    whole = tmp_path / "whole"
    assert _run(_command(out, pairs, "--slots", str(slots), "--resume", a=_slow(roots, seconds)), out).returncode == 0
    assert _run(_command(whole, pairs, "--slots", "4"), whole).returncode == 0
    assert _content(out)["pgn"] == _content(whole)["pgn"]


def test_a_limit_that_withholds_nothing_changes_nothing(tmp_path: Path) -> None:
    out = tmp_path / "late"
    # Every pair has started by the time the limit passes.
    slow = _slow(_roots(2), {0: 0.1, 1: 0.1})
    assert _run(_command(out, 2, "--slots", "2", "--wall-limit-s", "0.5", a=slow, max_plies=24), out).returncode == 0
    assert "WALL LIMIT" not in _log(out)
    assert len(_games(out)) == 4


def test_the_queue_decides_on_a_pair_before_its_first_move_only() -> None:
    now = [0.0]
    pairs = _module().PairQueue(range(5), limit_s=10.0, clock=lambda: now[0])
    assert [pairs.take(), pairs.take()] == [0, 1]
    now[0] = 9.999
    assert pairs.take() == 2
    now[0] = 10.0
    assert pairs.take() is None
    assert pairs.limited
    now[0] = 0.0
    assert pairs.take() == 3, "nothing but the clock withholds a pair"

    empty = _module().PairQueue([], limit_s=0.0, clock=lambda: 5.0)
    assert empty.take() is None
    assert not empty.limited


@pytest.mark.parametrize("fault", ["crash", "hang"])
def test_one_slot_s_fault_stops_every_slot_unscored_and_resume_replays_the_rest(tmp_path: Path, fault: str) -> None:
    pairs = 6
    roots = _roots(pairs)
    # Pair 0's first game takes 30 s. Pair 1's engine fails long before, and pair 2, finished by then, is not yet logged.
    slow = ";".join(_slow(roots, {0: 2.5, 1: 0.5})[1::2])
    fault_args = ["--fault-root", f"{roots[1].split()[0]}:{fault}", "--fault-once-file", str(tmp_path / "faulted")]
    extra = ("--slots", "3", "--move-timeout-s", "3", "--engine-start-timeout-s", "20")
    out = tmp_path / "faulty"
    started = time.monotonic()
    # B fails; A's first move of a game is allowed 20 s, which this test must not need.
    done = _run(_command(out, pairs, *extra, b=fault_args, max_plies=24), out, FAKE_UCI_SLOW_ROOTS=slow)
    took = time.monotonic() - started
    assert done.returncode == 1
    text = _log(out)
    assert text.count("[match] ABORTED UNSCORED in game") == 1
    # What is reported last is the failure itself, not what closing the engines after it raised.
    assert re.search(r"^SlotFailure: slot \d, game 3: ", text.rstrip().splitlines()[-1]), text[-2000:]
    assert _all_gone(_pids(out)), "an engine of another slot was left running"
    assert took < 25, "the other slots' games were waited for"

    event = json.loads((out / "games.jsonl.events.jsonl").read_text().splitlines()[0])
    assert event["kind"] == ("engine_terminated" if fault == "crash" else "no_bestmove_before_deadline")
    assert (event["game_index"], event["offender"], event["offender_seat"]) == (2, "blue", "B")
    assert event["slot"] in (1, 2, 3)
    # Only the first games of the schedule are ever in the log.
    logged = [g["game_index"] for g in _games(out)] if (out / "games.jsonl").exists() else []
    assert logged == list(range(len(logged)))
    assert len(logged) <= 2
    assert "finished game(s) waited for an earlier one" in text
    assert "Score 95% CI" not in text

    assert _run(_command(out, pairs, *extra, "--resume", b=fault_args, max_plies=24), out).returncode == 0, _log(out)
    whole = tmp_path / "whole"
    assert _run(_command(whole, pairs, max_plies=24), whole).returncode == 0
    assert _content(out)["pgn"] == _content(whole)["pgn"]
    assert _content(out)["games"] == [
        {**g, "bounds": _games(out)[0]["bounds"]} for g in _content(whole)["games"]
    ]


@pytest.mark.parametrize("how", ["group", "interrupt"])
def test_a_stop_leaves_no_engine_of_any_slot(tmp_path: Path, how: str) -> None:
    """TERM to the harness's process group, as `timeout` and the launchers send it, and an interrupt to the harness alone."""
    pairs = 6
    out = tmp_path / "stopped"
    command = _command(out, pairs, "--slots", "3", a=_slow(_roots(pairs), dict.fromkeys(range(pairs), 0.1)))
    # A shell's background job ignores the interrupt, and so would every process under it.
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with (out / "match.log").open("a") as log:
            proc = subprocess.Popen(command, cwd=out, env=ENV, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    finally:
        signal.signal(signal.SIGINT, before)
    try:
        end = time.monotonic() + 120
        while (out / "moves.csv").exists() is False or "game log ->" not in _log(out):
            assert proc.poll() is None, _log(out)
            assert time.monotonic() < end
            time.sleep(0.05)
        time.sleep(1.0)
        pids = _pids(out)
        assert len(pids) == 6
        assert all(map(_alive, pids))
        assert {os.getpgid(p) for p in pids} == {proc.pid}, "an engine outside the group outlives a stop of the group"
        if how == "group":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            os.kill(proc.pid, signal.SIGINT)
        assert proc.wait(timeout=60) != 0
        assert _all_gone(pids)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=30)
    assert "Score 95% CI" not in _log(out)


def test_an_engine_that_cannot_start_leaves_no_other_slot_behind(tmp_path: Path) -> None:
    out = tmp_path / "start"
    command = _command(out, 4, "--slots", "3", "--engine-start-timeout-s", "8", b=["--slow-ready", "30"])
    assert _run(command, out).returncode == 1
    pids = [int(x) for x in re.findall(r"slot \d+ A pid (\d+)", _log(out))]
    assert len(pids) == 3
    assert _all_gone(pids)
    assert "--engine-start-timeout-s" in _log(out)
